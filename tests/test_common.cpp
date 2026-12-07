#include "common/bin_io.hpp"
#include "common/cli.hpp"
#include "common/memory.hpp"
#include "common/timer.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <new>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <type_traits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

int g_failures = 0;

void fail_msg(const char* expr, int line, const std::string& detail = "") {
    ++g_failures;
    std::cerr << "[FAIL] line " << line << ": " << expr;
    if (!detail.empty()) {
        std::cerr << " (" << detail << ")";
    }
    std::cerr << '\n';
}

#define CHECK(expr)                                                     \
    do {                                                                \
        if (!(expr)) {                                                  \
            fail_msg(#expr, __LINE__);                                  \
        }                                                               \
    } while (false)

#define CHECK_MSG(expr, msg)                                            \
    do {                                                                \
        if (!(expr)) {                                                  \
            fail_msg(#expr, __LINE__, (msg));                           \
        }                                                               \
    } while (false)

template <typename ExceptionT, typename Fn>
void expect_throw_with_exit(Fn&& fn, int expected_exit, const char* label) {
    try {
        fn();
        fail_msg(label, __LINE__, "expected exception, none thrown");
    } catch (const ExceptionT& e) {
        const int code = cli::exit_code_from_exception(e);
        if (code != expected_exit) {
            fail_msg(label, __LINE__,
                     "expected exit " + std::to_string(expected_exit) +
                         ", got " + std::to_string(code) + ": " + e.what());
        }
    } catch (const std::exception& e) {
        fail_msg(label, __LINE__,
                 std::string("unexpected exception type: ") + e.what());
    }
}

std::filesystem::path unique_temp_path(const std::string& prefix,
                                       const std::string& ext) {
    static std::atomic<std::uint64_t> counter{0ULL};
    const std::uint64_t seq = counter.fetch_add(1ULL, std::memory_order_relaxed);
    const auto ticks = static_cast<std::uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    const std::string name = prefix + "_" + std::to_string(ticks) + "_" +
                             std::to_string(seq) + ext;
    return std::filesystem::temp_directory_path() / name;
}

class TempFileGuard {
public:
    explicit TempFileGuard(std::filesystem::path p) : path_(std::move(p)) {}
    ~TempFileGuard() {
        std::error_code ec;
        std::filesystem::remove(path_, ec);
    }
    TempFileGuard(const TempFileGuard&) = delete;
    TempFileGuard& operator=(const TempFileGuard&) = delete;

    const std::filesystem::path& path() const noexcept { return path_; }
    std::string str() const { return path_.string(); }

private:
    std::filesystem::path path_;
};

class TempDirGuard {
public:
    explicit TempDirGuard(std::filesystem::path p) : path_(std::move(p)) {
        std::filesystem::create_directories(path_);
    }
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
    }
    TempDirGuard(const TempDirGuard&) = delete;
    TempDirGuard& operator=(const TempDirGuard&) = delete;

    std::string str() const { return path_.string(); }

private:
    std::filesystem::path path_;
};

void write_raw_bytes(const std::filesystem::path& path, const void* data,
                     std::size_t bytes) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    CHECK(ofs.is_open());
    if (bytes > 0U) {
        ofs.write(reinterpret_cast<const char*>(data),
                  static_cast<std::streamsize>(bytes));
    }
    ofs.flush();
    CHECK(ofs.good());
}

void write_bin_matrix(const std::filesystem::path& path,
                      const char magic[4],
                      std::uint32_t version,
                      std::uint64_t num_points,
                      std::uint64_t num_dims,
                      const std::vector<double>& payload,
                      std::size_t extra_trailing_bytes = 0U) {
    bin_io::BinHeader hdr{};
    std::memcpy(hdr.magic, magic, 4);
    hdr.version = version;
    hdr.num_points = num_points;
    hdr.num_dims = num_dims;

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    CHECK(ofs.is_open());
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    if (!payload.empty()) {
        ofs.write(reinterpret_cast<const char*>(payload.data()),
                  static_cast<std::streamsize>(payload.size() * sizeof(double)));
    }
    for (std::size_t i = 0; i < extra_trailing_bytes; ++i) {
        const char zero = 0;
        ofs.write(&zero, 1);
    }
    ofs.flush();
    CHECK(ofs.good());
}

void busy_wait_ms(double min_ms) {
    const auto t0 = timer::now();
    volatile std::uint64_t spin = 0ULL;
    while (timer::elapsed_ms(t0, timer::now()) < min_ms) {
        for (int i = 0; i < 1000; ++i) {
            spin = spin + 1ULL;
        }
    }
}

bin_io::BinHeader make_header_only_check() {
    static_assert(std::is_trivially_copyable_v<bin_io::BinHeader>,
                  "BinHeader must be trivially copyable");
    static_assert(sizeof(bin_io::BinHeader) == 24,
                  "BinHeader must be 24 bytes");
    static_assert(offsetof(bin_io::BinHeader, magic) == 0,
                  "magic offset must be 0");
    static_assert(offsetof(bin_io::BinHeader, version) == 4,
                  "version offset must be 4");
    static_assert(offsetof(bin_io::BinHeader, num_points) == 8,
                  "num_points offset must be 8");
    static_assert(offsetof(bin_io::BinHeader, num_dims) == 16,
                  "num_dims offset must be 16");
    static_assert(sizeof(double) == 8, "double must be 8 bytes");
    return bin_io::BinHeader{};
}

void test_bin_io() {
    (void)make_header_only_check();

    // 1. Valid full and sliced matrix loads
    {
        TempFileGuard tf(unique_temp_path("ttss_valid", ".bin"));
        const std::uint64_t N = 4ULL;
        const std::uint64_t D = 3ULL;
        const std::vector<double> vals = {
            1.5, -2.25, 3.0,
            4.125, -0.0, -6.5,
            7.75, 8.25, 9.5,
            -10.0, 11.5, 12.125
        };
        write_bin_matrix(tf.path(), "TTSS", 1U, N, D, vals);

        const bin_io::MatrixData full = bin_io::load_matrix(tf.str());
        CHECK(full.n == N);
        CHECK(full.d == D);
        CHECK(full.data == vals);
        CHECK(std::isfinite(full.data[4]) && std::signbit(full.data[4]));

        const bin_io::MatrixData exact_full = bin_io::load_matrix(tf.str(), N, D);
        CHECK(exact_full.n == N);
        CHECK(exact_full.d == D);
        CHECK(exact_full.data == vals);

        const bin_io::MatrixData slice_n = bin_io::load_matrix(tf.str(), 2ULL, 0ULL);
        CHECK(slice_n.n == 2ULL);
        CHECK(slice_n.d == D);
        CHECK(slice_n.data == std::vector<double>({1.5, -2.25, 3.0, 4.125, 0.0, -6.5}));

        const bin_io::MatrixData slice_d = bin_io::load_matrix(tf.str(), 0ULL, 2ULL);
        CHECK(slice_d.n == N);
        CHECK(slice_d.d == 2ULL);
        CHECK(slice_d.data ==
              std::vector<double>({1.5, -2.25, 4.125, 0.0, 7.75, 8.25, -10.0, 11.5}));

        const bin_io::MatrixData slice_nd = bin_io::load_matrix(tf.str(), 3ULL, 2ULL);
        CHECK(slice_nd.n == 3ULL);
        CHECK(slice_nd.d == 2ULL);
        CHECK(slice_nd.data ==
              std::vector<double>({1.5, -2.25, 4.125, 0.0, 7.75, 8.25}));

        // Out-of-bounds slicing -> std::invalid_argument (exit 2)
        expect_throw_with_exit<std::invalid_argument>(
            [&]() { (void)bin_io::load_matrix(tf.str(), N + 1ULL, 0ULL); },
            2, "limit_n > N");
        expect_throw_with_exit<std::invalid_argument>(
            [&]() { (void)bin_io::load_matrix(tf.str(), 0ULL, D + 1ULL); },
            2, "limit_d > D");
    }

    // 2. Missing file & directory path -> I/O error (NOT BinFormatError, exit 1)
    {
        const auto missing = unique_temp_path("ttss_missing", ".bin");
        try {
            (void)bin_io::load_matrix(missing.string());
            fail_msg("missing file load_matrix", __LINE__, "expected exception");
        } catch (const bin_io::BinFormatError& e) {
            fail_msg("missing file must not throw BinFormatError", __LINE__, e.what());
        } catch (const std::exception& e) {
            CHECK(cli::exit_code_from_exception(e) == 1);
        }

        TempDirGuard td(unique_temp_path("ttss_dir", ""));
        try {
            (void)bin_io::load_matrix(td.str());
            fail_msg("directory path load_matrix", __LINE__, "expected exception");
        } catch (const bin_io::BinFormatError& e) {
            fail_msg("directory path must not throw BinFormatError", __LINE__, e.what());
        } catch (const std::exception& e) {
            CHECK(cli::exit_code_from_exception(e) == 1);
        }
    }

    // 3. Corrupted headers & sizes -> BinFormatError (exit 3)
    {
        TempFileGuard tf_empty(unique_temp_path("ttss_empty", ".bin"));
        write_raw_bytes(tf_empty.path(), nullptr, 0U);
        expect_throw_with_exit<bin_io::BinFormatError>(
            [&]() { (void)bin_io::load_matrix(tf_empty.str()); },
            3, "0-byte file");

        TempFileGuard tf_short(unique_temp_path("ttss_short", ".bin"));
        const char short_buf[23] = {'T', 'T', 'S', 'S'};
        write_raw_bytes(tf_short.path(), short_buf, sizeof(short_buf));
        expect_throw_with_exit<bin_io::BinFormatError>(
            [&]() { (void)bin_io::load_matrix(tf_short.str()); },
            3, "23-byte file");

        TempFileGuard tf_magic(unique_temp_path("ttss_magic", ".bin"));
        write_bin_matrix(tf_magic.path(), "ABCD", 1U, 1ULL, 1ULL, {1.0});
        expect_throw_with_exit<bin_io::BinFormatError>(
            [&]() { (void)bin_io::load_matrix(tf_magic.str()); },
            3, "bad magic");

        TempFileGuard tf_ver0(unique_temp_path("ttss_ver0", ".bin"));
        write_bin_matrix(tf_ver0.path(), "TTSS", 0U, 1ULL, 1ULL, {1.0});
        expect_throw_with_exit<bin_io::BinFormatError>(
            [&]() { (void)bin_io::load_matrix(tf_ver0.str()); },
            3, "version 0");

        TempFileGuard tf_ver2(unique_temp_path("ttss_ver2", ".bin"));
        write_bin_matrix(tf_ver2.path(), "TTSS", 2U, 1ULL, 1ULL, {1.0});
        expect_throw_with_exit<bin_io::BinFormatError>(
            [&]() { (void)bin_io::load_matrix(tf_ver2.str()); },
            3, "version 2");

        TempFileGuard tf_n0(unique_temp_path("ttss_n0", ".bin"));
        write_bin_matrix(tf_n0.path(), "TTSS", 1U, 0ULL, 2ULL, {});
        expect_throw_with_exit<bin_io::BinFormatError>(
            [&]() { (void)bin_io::load_matrix(tf_n0.str()); },
            3, "N == 0");

        TempFileGuard tf_d0(unique_temp_path("ttss_d0", ".bin"));
        write_bin_matrix(tf_d0.path(), "TTSS", 1U, 2ULL, 0ULL, {});
        expect_throw_with_exit<bin_io::BinFormatError>(
            [&]() { (void)bin_io::load_matrix(tf_d0.str()); },
            3, "D == 0");

        TempFileGuard tf_ovf1(unique_temp_path("ttss_ovf1", ".bin"));
        write_bin_matrix(tf_ovf1.path(), "TTSS", 1U,
                         std::numeric_limits<std::uint64_t>::max(), 2ULL, {});
        expect_throw_with_exit<bin_io::BinFormatError>(
            [&]() { (void)bin_io::load_matrix(tf_ovf1.str()); },
            3, "N*D uint64 overflow");

        TempFileGuard tf_ovf2(unique_temp_path("ttss_ovf2", ".bin"));
        const std::uint64_t huge_elems =
            (std::numeric_limits<std::uint64_t>::max() / sizeof(double)) + 1ULL;
        write_bin_matrix(tf_ovf2.path(), "TTSS", 1U, huge_elems, 1ULL, {});
        expect_throw_with_exit<bin_io::BinFormatError>(
            [&]() { (void)bin_io::load_matrix(tf_ovf2.str()); },
            3, "byte-size uint64 overflow");

        TempFileGuard tf_ovf3(unique_temp_path("ttss_ovf3", ".bin"));
        const std::uint64_t wrap24_elems =
            ((std::numeric_limits<std::uint64_t>::max() - 24ULL) / sizeof(double)) + 1ULL;
        write_bin_matrix(tf_ovf3.path(), "TTSS", 1U, wrap24_elems, 1ULL, {});
        expect_throw_with_exit<bin_io::BinFormatError>(
            [&]() { (void)bin_io::load_matrix(tf_ovf3.str()); },
            3, "24 + N*D*8 exact 2^64 wrap overflow");

        TempFileGuard tf_trunc(unique_temp_path("ttss_trunc", ".bin"));
        write_bin_matrix(tf_trunc.path(), "TTSS", 1U, 2ULL, 2ULL, {1.0, 2.0, 3.0});
        expect_throw_with_exit<bin_io::BinFormatError>(
            [&]() { (void)bin_io::load_matrix(tf_trunc.str()); },
            3, "truncated payload");

        TempFileGuard tf_trail(unique_temp_path("ttss_trail", ".bin"));
        write_bin_matrix(tf_trail.path(), "TTSS", 1U, 2ULL, 2ULL,
                         {1.0, 2.0, 3.0, 4.0}, 1U);
        expect_throw_with_exit<bin_io::BinFormatError>(
            [&]() { (void)bin_io::load_matrix(tf_trail.str()); },
            3, "trailing byte");
    }

    // 4. Non-finite values inside vs outside loaded slice
    {
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        const double pinf = std::numeric_limits<double>::infinity();
        const double ninf = -std::numeric_limits<double>::infinity();

        TempFileGuard tf_nan(unique_temp_path("ttss_nan", ".bin"));
        write_bin_matrix(tf_nan.path(), "TTSS", 1U, 2ULL, 2ULL,
                         {1.0, qnan, 3.0, 4.0});
        expect_throw_with_exit<bin_io::BinFormatError>(
            [&]() { (void)bin_io::load_matrix(tf_nan.str()); },
            3, "qNaN in matrix");

        // Write raw IEEE 754 signaling NaN bit pattern (0x7FF0000000000001) to disk
        TempFileGuard tf_snan(unique_temp_path("ttss_snan", ".bin"));
        {
            bin_io::BinHeader hdr{};
            std::memcpy(hdr.magic, "TTSS", 4);
            hdr.version = 1U;
            hdr.num_points = 2ULL;
            hdr.num_dims = 2ULL;
            const std::uint64_t raw_vals[4] = {
                0x3FF0000000000000ULL, // 1.0
                0x7FF0000000000001ULL, // sNaN
                0x4008000000000000ULL, // 3.0
                0x4010000000000000ULL  // 4.0
            };
            std::ofstream ofs(tf_snan.path(), std::ios::binary | std::ios::trunc);
            CHECK(ofs.is_open());
            ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
            ofs.write(reinterpret_cast<const char*>(raw_vals), sizeof(raw_vals));
            ofs.flush();
            CHECK(ofs.good());
        }
        expect_throw_with_exit<bin_io::BinFormatError>(
            [&]() { (void)bin_io::load_matrix(tf_snan.str()); },
            3, "sNaN in matrix");

        TempFileGuard tf_pinf(unique_temp_path("ttss_pinf", ".bin"));
        write_bin_matrix(tf_pinf.path(), "TTSS", 1U, 2ULL, 2ULL,
                         {1.0, 2.0, pinf, 4.0});
        expect_throw_with_exit<bin_io::BinFormatError>(
            [&]() { (void)bin_io::load_matrix(tf_pinf.str()); },
            3, "+Inf in matrix");

        TempFileGuard tf_ninf(unique_temp_path("ttss_ninf", ".bin"));
        write_bin_matrix(tf_ninf.path(), "TTSS", 1U, 2ULL, 2ULL,
                         {1.0, 2.0, 3.0, ninf});
        expect_throw_with_exit<bin_io::BinFormatError>(
            [&]() { (void)bin_io::load_matrix(tf_ninf.str()); },
            3, "-Inf in matrix");

        // 4x4 matrix: top-left 2x2 is finite, outside slice has NaN/+Inf/-Inf
        TempFileGuard tf_slice_nan(unique_temp_path("ttss_slice_nan", ".bin"));
        const std::vector<double> mixed = {
            1.0, 2.0, 99.0, qnan,
            3.0, 4.0, 98.0, 97.0,
            96.0, 95.0, 94.0, 93.0,
            pinf, 92.0, 91.0, ninf
        };
        write_bin_matrix(tf_slice_nan.path(), "TTSS", 1U, 4ULL, 4ULL, mixed);

        const bin_io::MatrixData clean_slice =
            bin_io::load_matrix(tf_slice_nan.str(), 2ULL, 2ULL);
        CHECK(clean_slice.n == 2ULL);
        CHECK(clean_slice.d == 2ULL);
        CHECK(clean_slice.data == std::vector<double>({1.0, 2.0, 3.0, 4.0}));

        expect_throw_with_exit<bin_io::BinFormatError>(
            [&]() { (void)bin_io::load_matrix(tf_slice_nan.str(), 2ULL, 0ULL); },
            3, "NaN in un-sliced column");
        expect_throw_with_exit<bin_io::BinFormatError>(
            [&]() { (void)bin_io::load_matrix(tf_slice_nan.str(), 0ULL, 2ULL); },
            3, "+Inf in un-sliced row");
    }
}

void test_timer() {
    static_assert(std::is_same_v<timer::Clock, std::chrono::steady_clock>,
                  "timer::Clock must be steady_clock");

    const auto t0 = timer::now();
    busy_wait_ms(4.0);
    const auto t1 = timer::now();
    const double free_ms = timer::elapsed_ms(t0, t1);
    CHECK(std::isfinite(free_ms) && free_ms >= 3.5);

    timer::Stopwatch sw;
    CHECK(sw.elapsed_ms() == 0.0);
    CHECK(sw.stop_ms() == 0.0);
    CHECK(sw.stop_ms() == 0.0);
    CHECK(sw.elapsed_ms() == 0.0);

    sw.start();
    busy_wait_ms(5.0);
    const double live_ms = sw.elapsed_ms();
    CHECK(std::isfinite(live_ms) && live_ms >= 4.0);

    const double stopped1 = sw.stop_ms();
    CHECK(std::isfinite(stopped1) && stopped1 >= live_ms);
    busy_wait_ms(2.0);
    CHECK(sw.elapsed_ms() == stopped1);
    CHECK(sw.stop_ms() == stopped1);

    sw.reset();
    CHECK(sw.elapsed_ms() == 0.0);
    CHECK(sw.stop_ms() == 0.0);

    sw.start();
    busy_wait_ms(3.0);
    const double restarted = sw.stop_ms();
    CHECK(std::isfinite(restarted) && restarted >= 2.5);

    double scoped_ms = -1.0;
    {
        timer::ScopedTimer st(scoped_ms);
        busy_wait_ms(4.0);
    }
    CHECK(std::isfinite(scoped_ms) && scoped_ms >= 3.5);

    double accum_ms = 10.0;
    {
        timer::AccumulatingTimer at1(accum_ms);
        busy_wait_ms(3.0);
    }
    const double after_first = accum_ms;
    CHECK(std::isfinite(after_first) && after_first >= 12.5);
    {
        timer::AccumulatingTimer at2(accum_ms);
        busy_wait_ms(3.0);
    }
    CHECK(std::isfinite(accum_ms) && accum_ms >= after_first + 2.5);
}

void test_memory() {
    const std::uint64_t rss_before = memory::get_peak_rss_bytes();
    CHECK(rss_before > 0ULL);

    // Touch 24 MiB of doubles so Peak RSS clearly reflects >= 16 MiB.
    constexpr std::size_t kElems = 3ULL * 1024ULL * 1024ULL;
    std::vector<double> big_buf(kElems, 0.0);
    for (std::size_t i = 0; i < kElems; ++i) {
        big_buf[i] = static_cast<double>((i & 1023U) + 1U);
    }
    volatile double touch_sink = 0.0;
    double local_sum = 0.0;
    for (std::size_t i = 0; i < kElems; i += 512U) {
        local_sum += big_buf[i];
    }
    touch_sink = local_sum;
    (void)touch_sink;

    const std::uint64_t rss_after = memory::get_peak_rss_bytes();
    CHECK(rss_after >= 16ULL * 1024ULL * 1024ULL);
    CHECK(rss_after >= rss_before);
}

cli::DotCliOptions parse_dot_vec(const std::vector<std::string>& args,
                                 cli::BuildTarget target,
                                 int mpi_comm_size = 1) {
    std::vector<const char*> ptrs;
    ptrs.reserve(args.size());
    for (const auto& s : args) {
        ptrs.push_back(s.c_str());
    }
    return cli::parse_dot_cli(static_cast<int>(ptrs.size()), ptrs.data(),
                              target, mpi_comm_size);
}

cli::KMeansCliOptions parse_kmeans_vec(const std::vector<std::string>& args,
                                       cli::BuildTarget target,
                                       int mpi_comm_size = 1) {
    std::vector<const char*> ptrs;
    ptrs.reserve(args.size());
    for (const auto& s : args) {
        ptrs.push_back(s.c_str());
    }
    return cli::parse_kmeans_cli(static_cast<int>(ptrs.size()), ptrs.data(),
                                 target, mpi_comm_size);
}

void test_cli_build_target_and_exit_codes() {
#if defined(TARGET_SEQ)
    CHECK(cli::current_build_target() == cli::BuildTarget::Seq);
#elif defined(TARGET_SEQ_SIMD)
    CHECK(cli::current_build_target() == cli::BuildTarget::SeqSimd);
#elif defined(TARGET_OMP)
    CHECK(cli::current_build_target() == cli::BuildTarget::Omp);
#elif defined(TARGET_MPI)
    CHECK(cli::current_build_target() == cli::BuildTarget::Mpi);
#elif defined(TARGET_DEBUG)
    CHECK(cli::current_build_target() == cli::BuildTarget::Debug);
#elif defined(TARGET_ASAN)
    CHECK(cli::current_build_target() == cli::BuildTarget::Asan);
#endif

    CHECK(!cli::to_string(cli::BuildTarget::Seq).empty());
    CHECK(!cli::to_string(cli::BuildTarget::SeqSimd).empty());
    CHECK(!cli::to_string(cli::BuildTarget::Omp).empty());
    CHECK(!cli::to_string(cli::BuildTarget::Mpi).empty());
    CHECK(!cli::to_string(cli::BuildTarget::Debug).empty());
    CHECK(!cli::to_string(cli::BuildTarget::Asan).empty());

    struct PlainException : std::exception {
        const char* what() const noexcept override { return "plain"; }
    };

    CHECK(cli::exit_code_from_exception(bin_io::BinFormatError("fmt")) == 3);
    CHECK(cli::exit_code_from_exception(std::invalid_argument("arg")) == 2);
    CHECK(cli::exit_code_from_exception(std::logic_error("logic")) == 2);
    CHECK(cli::exit_code_from_exception(
              std::system_error(std::make_error_code(std::errc::io_error))) == 1);
    CHECK(cli::exit_code_from_exception(std::runtime_error("rt")) == 1);
    CHECK(cli::exit_code_from_exception(std::bad_alloc()) == 1);
    CHECK(cli::exit_code_from_exception(PlainException{}) == 1);
}

void test_cli_parsing_and_defaults() {
    // Dot defaults + N=0 boundary
    {
        const auto d = parse_dot_vec({"dot_cli", "--variant", "seq"},
                                     cli::BuildTarget::Seq);
        CHECK(d.variant == "seq");
        CHECK(d.n == 1000000ULL);
        CHECK(d.threads == 1);
        CHECK(d.schedule == cli::OmpScheduleKind::Static);
        CHECK(d.schedule_str == "static");
        CHECK(d.chunk == 0);
        CHECK(d.reps == 1U);
        CHECK(d.verify == true);
        CHECK(d.json == false);

        const auto d0 = parse_dot_vec({"dot_cli", "--variant=seq", "--n=0"},
                                      cli::BuildTarget::Seq);
        CHECK(d0.n == 0ULL);
    }

    // Dot space vs '=' equivalence + mutable char* overload
    {
        const auto a = parse_dot_vec(
            {"dot_cli", "--variant", "omp_padded", "--n", "2000000", "--threads",
             "4", "--schedule", "dynamic", "--chunk", "64", "--reps", "3",
             "--verify", "0", "--json"},
            cli::BuildTarget::Omp);
        const auto b = parse_dot_vec(
            {"dot_cli", "--variant=omp_padded", "--n=2000000", "--threads=4",
             "--schedule=dynamic", "--chunk=64", "--reps=3", "--verify=0",
             "--json"},
            cli::BuildTarget::Omp);
        CHECK(a.variant == b.variant && a.variant == "omp_padded");
        CHECK(a.n == b.n && a.n == 2000000ULL);
        CHECK(a.threads == b.threads && a.threads == 4);
        CHECK(a.schedule == b.schedule && a.schedule == cli::OmpScheduleKind::Dynamic);
        CHECK(a.schedule_str == b.schedule_str && a.schedule_str == "dynamic");
        CHECK(a.chunk == b.chunk && a.chunk == 64);
        CHECK(a.reps == b.reps && a.reps == 3U);
        CHECK(a.verify == b.verify && a.verify == false);
        CHECK(a.json == b.json && a.json == true);

        std::vector<std::string> mut_storage = {
            "dot_cli", "--variant", "omp_fs", "--threads", "2", "--schedule", "guided"};
        std::vector<char*> mut_argv;
        for (auto& s : mut_storage) {
            mut_argv.push_back(&s[0]);
        }
        const auto mut_parsed = cli::parse_dot_cli(
            static_cast<int>(mut_argv.size()), mut_argv.data(), cli::BuildTarget::Omp);
        CHECK(mut_parsed.variant == "omp_fs");
        CHECK(mut_parsed.threads == 2);
        CHECK(mut_parsed.schedule == cli::OmpScheduleKind::Guided);
        CHECK(mut_parsed.schedule_str == "guided");
    }

    // KMeans defaults + space vs '=' equivalence
    {
        const auto km_def = parse_kmeans_vec(
            {"kmeans_cli", "--input", "data/in.bin", "--variant", "seq", "--k", "8"},
            cli::BuildTarget::Seq);
        CHECK(km_def.input_path == "data/in.bin");
        CHECK(km_def.variant == "seq");
        CHECK(km_def.k == 8ULL);
        CHECK(km_def.limit_n == 0ULL);
        CHECK(km_def.limit_d == 0ULL);
        CHECK(km_def.init_method == "forgy");
        CHECK(km_def.init_parallel == false);
        CHECK(km_def.mode == "fixed_iter");
        CHECK(km_def.max_iter == 20U);
        CHECK(km_def.tol == 1e-6);
        CHECK(km_def.seed == 42ULL);
        CHECK(km_def.threads == 1);
        CHECK(km_def.schedule == cli::OmpScheduleKind::Static);
        CHECK(km_def.schedule_str == "static");
        CHECK(km_def.chunk == 0);
        CHECK(km_def.sse_log_path.empty());
        CHECK(km_def.json == false);

        const auto a = parse_kmeans_vec(
            {"kmeans_cli", "--input", "x.bin", "--variant", "omp_fused_padded_simd",
             "--k", "16", "--n", "5000", "--d", "8", "--init", "kmeanspp",
             "--init-omp", "1", "--mode", "tol", "--max-iter", "50", "--tol",
             "1e-4", "--seed", "123", "--threads", "4", "--schedule", "guided",
             "--chunk", "32", "--sse-log", "sse.csv", "--json"},
            cli::BuildTarget::Omp);
        const auto b = parse_kmeans_vec(
            {"kmeans_cli", "--input=x.bin", "--variant=omp_fused_padded_simd",
             "--k=16", "--n=5000", "--d=8", "--init=kmeanspp", "--init-omp=1",
             "--mode=tol", "--max-iter=50", "--tol=1e-4", "--seed=123",
             "--threads=4", "--schedule=guided", "--chunk=32",
             "--sse-log=sse.csv", "--json"},
            cli::BuildTarget::Omp);
        CHECK(a.input_path == b.input_path && a.input_path == "x.bin");
        CHECK(a.variant == b.variant && a.variant == "omp_fused_padded_simd");
        CHECK(a.k == b.k && a.k == 16ULL);
        CHECK(a.limit_n == b.limit_n && a.limit_n == 5000ULL);
        CHECK(a.limit_d == b.limit_d && a.limit_d == 8ULL);
        CHECK(a.init_method == b.init_method && a.init_method == "kmeanspp");
        CHECK(a.init_parallel == b.init_parallel && a.init_parallel == true);
        CHECK(a.mode == b.mode && a.mode == "tol");
        CHECK(a.max_iter == b.max_iter && a.max_iter == 50U);
        CHECK(a.tol == b.tol && a.tol == 1e-4);
        CHECK(a.seed == b.seed && a.seed == 123ULL);
        CHECK(a.threads == b.threads && a.threads == 4);
        CHECK(a.schedule == b.schedule && a.schedule == cli::OmpScheduleKind::Guided);
        CHECK(a.schedule_str == b.schedule_str && a.schedule_str == "guided");
        CHECK(a.chunk == b.chunk && a.chunk == 32);
        CHECK(a.sse_log_path == b.sse_log_path && a.sse_log_path == "sse.csv");
        CHECK(a.json == b.json && a.json == true);
    }
}

void test_cli_strict_rejections() {
    // argc <= 0, argv == nullptr, null argv[i]
    expect_throw_with_exit<std::invalid_argument>(
        []() { (void)cli::parse_dot_cli(0, nullptr, cli::BuildTarget::Seq); },
        2, "dot argc==0, argv==nullptr");
    expect_throw_with_exit<std::invalid_argument>(
        []() { (void)cli::parse_dot_cli(1, nullptr, cli::BuildTarget::Seq); },
        2, "dot argc==1, argv==nullptr");
    expect_throw_with_exit<std::invalid_argument>(
        []() { (void)cli::parse_dot_cli(-1, nullptr, cli::BuildTarget::Seq); },
        2, "dot argc==-1, argv==nullptr");
    expect_throw_with_exit<std::invalid_argument>(
        []() { (void)cli::parse_dot_cli(2, nullptr, cli::BuildTarget::Seq); },
        2, "dot argc==2, argv==nullptr");
    {
        const char* bad_argv[] = {"dot_cli", nullptr};
        expect_throw_with_exit<std::invalid_argument>(
            [&]() { (void)cli::parse_dot_cli(2, bad_argv, cli::BuildTarget::Seq); },
            2, "dot null argv[1]");
    }
    expect_throw_with_exit<std::invalid_argument>(
        []() { (void)cli::parse_kmeans_cli(0, nullptr, cli::BuildTarget::Seq); },
        2, "kmeans argc==0, argv==nullptr");
    expect_throw_with_exit<std::invalid_argument>(
        []() { (void)cli::parse_kmeans_cli(1, nullptr, cli::BuildTarget::Seq); },
        2, "kmeans argc==1, argv==nullptr");
    expect_throw_with_exit<std::invalid_argument>(
        []() { (void)cli::parse_kmeans_cli(2, nullptr, cli::BuildTarget::Seq); },
        2, "kmeans argc==2, argv==nullptr");
    {
        const char* bad_argv[] = {"kmeans_cli", "--input", nullptr};
        expect_throw_with_exit<std::invalid_argument>(
            [&]() { (void)cli::parse_kmeans_cli(3, bad_argv, cli::BuildTarget::Seq); },
            2, "kmeans null argv[2]");
    }

    const std::vector<std::vector<std::string>> bad_dot_cases = {
        {"dot_cli"},
        {"dot_cli", "--variant", "bad_variant"},
        {"dot_cli", "--variant", "omp_reduction", "--unknown", "1"},
        {"dot_cli", "--variant", "omp_reduction", "--variant", "omp_reduction"},
        {"dot_cli", "--variant", "omp_reduction", "--json", "--json"},
        {"dot_cli", "--variant"},
        {"dot_cli", "--variant", "--n", "10"},
        {"dot_cli", "--variant="},
        {"dot_cli", "--variant", "omp_reduction", "--json=1"},
        {"dot_cli", "--variant", "omp_reduction", "--json=0"},
        {"dot_cli", "--variant", "omp_reduction", "--schedule", "mpi"},
        {"dot_cli", "--variant", "omp_reduction", "positional"},
        {"dot_cli", "--variant", "omp_reduction", "--n", "-1"},
        {"dot_cli", "--variant", "omp_reduction", "--n", "+10"},
        {"dot_cli", "--variant", "omp_reduction", "--n", "10abc"},
        {"dot_cli", "--variant", "omp_reduction", "--n", "99999999999999999999999999"},
        {"dot_cli", "--variant", "omp_reduction", "--reps", "0"},
        {"dot_cli", "--variant", "omp_reduction", "--reps", "4294967296"},
        {"dot_cli", "--variant", "omp_reduction", "--verify", "2"},
        {"dot_cli", "--variant", "omp_reduction", "--verify", "true"},
        {"dot_cli", "--variant", "omp_reduction", "--threads", "0"},
        {"dot_cli", "--variant", "omp_reduction", "--threads", "-1"},
        {"dot_cli", "--variant", "omp_reduction", "--threads", "2147483648"},
        {"dot_cli", "--variant", "omp_reduction", "--chunk", "-1"},
        {"dot_cli", "--variant", "omp_reduction", "--schedule", "auto"}
    };
    for (std::size_t i = 0; i < bad_dot_cases.size(); ++i) {
        const auto target = cli::BuildTarget::Omp;
        expect_throw_with_exit<std::invalid_argument>(
            [&]() { (void)parse_dot_vec(bad_dot_cases[i], target); },
            2, ("bad dot case #" + std::to_string(i)).c_str());
    }

    const std::vector<std::vector<std::string>> bad_kmeans_cases = {
        {"kmeans_cli", "--variant", "omp_critical", "--k", "4"}, // missing --input
        {"kmeans_cli", "--input", "a.bin", "--k", "4"},          // missing --variant
        {"kmeans_cli", "--input", "a.bin", "--variant", "omp_critical"}, // missing --k
        {"kmeans_cli", "--input", "a.bin", "--variant", "omp_critical", "--k", "0"},
        {"kmeans_cli", "--input", "a.bin", "--variant", "omp_critical", "--n", "5", "--k", "6"},
        {"kmeans_cli", "--input", "a.bin", "--variant", "omp_critical", "--k", "4", "--max-iter", "0"},
        {"kmeans_cli", "--input", "a.bin", "--variant", "omp_critical", "--k", "4", "--max-iter", "4294967296"},
        {"kmeans_cli", "--input", "a.bin", "--variant", "omp_critical", "--k", "4", "--tol", "nan"},
        {"kmeans_cli", "--input", "a.bin", "--variant", "omp_critical", "--k", "4", "--tol", "inf"},
        {"kmeans_cli", "--input", "a.bin", "--variant", "omp_critical", "--k", "4", "--tol", "-inf"},
        {"kmeans_cli", "--input", "a.bin", "--variant", "omp_critical", "--k", "4", "--tol", "1e309"},
        {"kmeans_cli", "--input", "a.bin", "--variant", "omp_critical", "--k", "4", "--tol", "1e-400"},
        {"kmeans_cli", "--input", "a.bin", "--variant", "omp_critical", "--k", "4", "--tol", "-0.1"},
        {"kmeans_cli", "--input", "a.bin", "--variant", "omp_critical", "--k", "4", "--tol", "1e-6abc"},
        {"kmeans_cli", "--input", "a.bin", "--variant", "omp_critical", "--k", "4", "--threads", "2147483648"},
        {"kmeans_cli", "--input", "a.bin", "--variant", "omp_critical", "--k", "4", "--chunk", "-1"},
        {"kmeans_cli", "--input", "a.bin", "--variant", "omp_critical", "--k", "4", "--init-omp", "2"},
        {"kmeans_cli", "--input", "a.bin", "--variant", "omp_critical", "--k", "4", "--init", "random"},
        {"kmeans_cli", "--input", "a.bin", "--variant", "omp_critical", "--k", "4", "--mode", "until"},
        {"kmeans_cli", "--input", "a.bin", "--variant", "omp_critical", "--k", "4", "--schedule", "mpi"},
        {"kmeans_cli", "--input", "a.bin", "--variant", "omp_critical", "--k", "4", "--json=1"},
        {"kmeans_cli", "--input", "a.bin", "--variant", "omp_critical", "--k", "4", "--k", "8"},
        {"kmeans_cli", "--input", "a.bin", "--variant", "omp_critical", "--k", "4", "--sse-log"},
        {"kmeans_cli", "--input", "a.bin", "--variant", "omp_critical", "--k", "4", "--sse-log="},
        {"kmeans_cli", "--input", "a.bin", "--variant", "omp_critical", "--k", "4", "--unknown", "x"},
        {"kmeans_cli", "--input", "a.bin", "--variant", "omp_critical", "--k", "4", "extra"}
    };
    for (std::size_t i = 0; i < bad_kmeans_cases.size(); ++i) {
        expect_throw_with_exit<std::invalid_argument>(
            [&]() { (void)parse_kmeans_vec(bad_kmeans_cases[i], cli::BuildTarget::Omp); },
            2, ("bad kmeans case #" + std::to_string(i)).c_str());
    }
}

void test_cli_compatibility_matrix() {
    // Seq
    {
        const auto d = parse_dot_vec({"dot_cli", "--variant", "seq"}, cli::BuildTarget::Seq);
        CHECK(d.threads == 1);
        expect_throw_with_exit<std::invalid_argument>(
            []() { (void)parse_dot_vec({"dot_cli", "--variant", "seq", "--threads", "2"}, cli::BuildTarget::Seq); },
            2, "Seq dot threads=2");
        expect_throw_with_exit<std::invalid_argument>(
            []() { (void)parse_dot_vec({"dot_cli", "--variant", "seq_simd"}, cli::BuildTarget::Seq); },
            2, "Seq dot seq_simd");
        expect_throw_with_exit<std::invalid_argument>(
            []() { (void)parse_dot_vec({"dot_cli", "--variant", "omp_reduction"}, cli::BuildTarget::Seq); },
            2, "Seq dot omp_reduction");
        expect_throw_with_exit<std::invalid_argument>(
            []() { (void)parse_dot_vec({"dot_cli", "--variant", "mpi"}, cli::BuildTarget::Seq); },
            2, "Seq dot mpi");

        const auto km = parse_kmeans_vec(
            {"kmeans_cli", "--input", "a.bin", "--variant", "seq", "--k", "4"},
            cli::BuildTarget::Seq);
        CHECK(km.threads == 1 && !km.init_parallel);
        expect_throw_with_exit<std::invalid_argument>(
            []() { (void)parse_kmeans_vec({"kmeans_cli", "--input", "a.bin", "--variant", "seq", "--k", "4", "--init-omp", "1"}, cli::BuildTarget::Seq); },
            2, "Seq kmeans init-omp 1");
        expect_throw_with_exit<std::invalid_argument>(
            []() { (void)parse_kmeans_vec({"kmeans_cli", "--input", "a.bin", "--variant", "seq", "--k", "4", "--threads", "2"}, cli::BuildTarget::Seq); },
            2, "Seq kmeans threads 2");
        expect_throw_with_exit<std::invalid_argument>(
            []() { (void)parse_kmeans_vec({"kmeans_cli", "--input", "a.bin", "--variant", "seq_simd", "--k", "4"}, cli::BuildTarget::Seq); },
            2, "Seq kmeans seq_simd");
    }

    // SeqSimd
    {
        const auto d = parse_dot_vec({"dot_cli", "--variant", "seq_simd"}, cli::BuildTarget::SeqSimd);
        CHECK(d.threads == 1);
        expect_throw_with_exit<std::invalid_argument>(
            []() { (void)parse_dot_vec({"dot_cli", "--variant", "seq"}, cli::BuildTarget::SeqSimd); },
            2, "SeqSimd dot seq");
        expect_throw_with_exit<std::invalid_argument>(
            []() { (void)parse_dot_vec({"dot_cli", "--variant", "seq_simd", "--threads", "2"}, cli::BuildTarget::SeqSimd); },
            2, "SeqSimd dot threads=2");

        const auto km = parse_kmeans_vec(
            {"kmeans_cli", "--input", "a.bin", "--variant", "seq_simd", "--k", "4"},
            cli::BuildTarget::SeqSimd);
        CHECK(km.threads == 1 && !km.init_parallel);
        expect_throw_with_exit<std::invalid_argument>(
            []() { (void)parse_kmeans_vec({"kmeans_cli", "--input", "a.bin", "--variant", "seq_simd", "--k", "4", "--init-omp", "1"}, cli::BuildTarget::SeqSimd); },
            2, "SeqSimd kmeans init-omp 1");
        expect_throw_with_exit<std::invalid_argument>(
            []() { (void)parse_kmeans_vec({"kmeans_cli", "--input", "a.bin", "--variant", "omp_critical", "--k", "4"}, cli::BuildTarget::SeqSimd); },
            2, "SeqSimd kmeans omp_critical");
    }

    // Omp / Debug / Asan
    const std::vector<cli::BuildTarget> omp_targets = {
        cli::BuildTarget::Omp, cli::BuildTarget::Debug, cli::BuildTarget::Asan};
    const std::vector<std::string> dot_omp_variants = {
        "omp_false_sharing", "omp_fs", "omp_padded", "omp_reduction"};
    const std::vector<std::string> km_omp_variants = {
        "omp_critical", "omp_atomic", "omp_thread_local", "omp_fused_padded_simd"};

    for (const auto tgt : omp_targets) {
        for (const auto& v : dot_omp_variants) {
            const auto d = parse_dot_vec({"dot_cli", "--variant", v, "--threads", "4"}, tgt);
            CHECK(d.variant == v && d.threads == 4);
        }
        expect_throw_with_exit<std::invalid_argument>(
            [&]() { (void)parse_dot_vec({"dot_cli", "--variant", "seq"}, tgt); },
            2, "Omp-like dot seq rejected");
        expect_throw_with_exit<std::invalid_argument>(
            [&]() { (void)parse_dot_vec({"dot_cli", "--variant", "mpi"}, tgt); },
            2, "Omp-like dot mpi rejected");

        for (const auto& v : km_omp_variants) {
            const auto km = parse_kmeans_vec(
                {"kmeans_cli", "--input", "a.bin", "--variant", v, "--k", "4",
                 "--threads", "4", "--init-omp", "1"},
                tgt);
            CHECK(km.variant == v && km.threads == 4 && km.init_parallel);
        }
        expect_throw_with_exit<std::invalid_argument>(
            [&]() { (void)parse_kmeans_vec({"kmeans_cli", "--input", "a.bin", "--variant", "seq_simd", "--k", "4"}, tgt); },
            2, "Omp-like kmeans seq_simd rejected");
        expect_throw_with_exit<std::invalid_argument>(
            [&]() { (void)parse_kmeans_vec({"kmeans_cli", "--input", "a.bin", "--variant", "mpi", "--k", "4"}, tgt); },
            2, "Omp-like kmeans mpi rejected");
    }

    // Mpi + idempotent re-validation
    {
        const auto km0 = parse_kmeans_vec(
            {"kmeans_cli", "--input", "a.bin", "--variant", "seq", "--k", "4", "--tol", "0.0"},
            cli::BuildTarget::Seq);
        CHECK(km0.tol == 0.0);

        auto d1 = parse_dot_vec({"dot_cli", "--variant", "mpi"}, cli::BuildTarget::Mpi, 4);
        CHECK(d1.threads == 4);
        CHECK(d1.schedule == cli::OmpScheduleKind::Static);
        CHECK(d1.schedule_str == "mpi");
        CHECK(d1.chunk == 0);
        cli::validate_dot_cli(d1, cli::BuildTarget::Mpi, 4); // idempotent
        CHECK(d1.threads == 4 && d1.schedule_str == "mpi");

        auto d2 = parse_dot_vec({"dot_cli", "--variant", "mpi", "--threads", "4",
                                 "--schedule", "dynamic", "--chunk", "16"},
                                cli::BuildTarget::Mpi, 4);
        CHECK(d2.threads == 4 && d2.schedule == cli::OmpScheduleKind::Static &&
              d2.schedule_str == "mpi" && d2.chunk == 0);

        expect_throw_with_exit<std::invalid_argument>(
            []() { (void)parse_dot_vec({"dot_cli", "--variant", "mpi", "--threads", "2"}, cli::BuildTarget::Mpi, 4); },
            2, "Mpi dot threads != 1 && != comm_size");
        expect_throw_with_exit<std::invalid_argument>(
            []() { (void)parse_dot_vec({"dot_cli", "--variant", "mpi"}, cli::BuildTarget::Mpi, 0); },
            2, "Mpi dot comm_size < 1");
        expect_throw_with_exit<std::invalid_argument>(
            []() { (void)parse_dot_vec({"dot_cli", "--variant", "omp_reduction"}, cli::BuildTarget::Mpi, 4); },
            2, "Mpi dot omp_reduction rejected");
        expect_throw_with_exit<std::invalid_argument>(
            [&]() {
                auto bad_sched = d1; // schedule_str == "mpi"
                bad_sched.variant = "omp_reduction";
                cli::validate_dot_cli(bad_sched, cli::BuildTarget::Omp, 1);
            },
            2, "schedule_str=='mpi' rejected on Omp");

        auto km1 = parse_kmeans_vec(
            {"kmeans_cli", "--input", "a.bin", "--variant", "mpi", "--k", "4"},
            cli::BuildTarget::Mpi, 4);
        CHECK(km1.threads == 4 && km1.schedule_str == "mpi" && km1.chunk == 0);
        cli::validate_kmeans_cli(km1, cli::BuildTarget::Mpi, 4); // idempotent
        CHECK(km1.threads == 4 && km1.schedule_str == "mpi");

        const auto km_t4 = parse_kmeans_vec(
            {"kmeans_cli", "--input", "a.bin", "--variant", "mpi", "--k", "4",
             "--threads", "4", "--schedule", "guided", "--chunk", "8"},
            cli::BuildTarget::Mpi, 4);
        CHECK(km_t4.threads == 4 && km_t4.schedule == cli::OmpScheduleKind::Static &&
              km_t4.schedule_str == "mpi" && km_t4.chunk == 0);

        expect_throw_with_exit<std::invalid_argument>(
            []() { (void)parse_kmeans_vec({"kmeans_cli", "--input", "a.bin", "--variant", "mpi", "--k", "4", "--threads", "3"}, cli::BuildTarget::Mpi, 4); },
            2, "Mpi kmeans threads mismatch");
        expect_throw_with_exit<std::invalid_argument>(
            []() { (void)parse_kmeans_vec({"kmeans_cli", "--input", "a.bin", "--variant", "mpi", "--k", "4", "--init-omp", "1"}, cli::BuildTarget::Mpi, 4); },
            2, "Mpi kmeans init-omp 1 rejected");
        expect_throw_with_exit<std::invalid_argument>(
            []() { (void)parse_kmeans_vec({"kmeans_cli", "--input", "a.bin", "--variant", "mpi", "--k", "4"}, cli::BuildTarget::Mpi, 0); },
            2, "Mpi kmeans comm_size < 1");
    }
}

void test_openmp_and_simd_guards() {
    constexpr std::size_t kLen = 1024U;
    std::vector<double> values(kLen, 1.5);
    double simd_sum = 0.0;

#if defined(_OPENMP) || defined(_OPENMP_SIMD)
#pragma omp simd reduction(+ : simd_sum)
#endif
    for (std::size_t i = 0; i < kLen; ++i) {
        simd_sum += values[i];
    }
    CHECK(std::abs(simd_sum - 1536.0) < 1e-9);

    double omp_sum = 0.0;
#ifdef _OPENMP
    const int max_threads = omp_get_max_threads();
    CHECK(max_threads >= 1);
#pragma omp parallel default(none) shared(values, kLen) reduction(+ : omp_sum)
    {
#pragma omp for schedule(static)
        for (std::size_t i = 0; i < kLen; ++i) {
            omp_sum += values[i];
        }
    }
#else
    for (std::size_t i = 0; i < kLen; ++i) {
        omp_sum += values[i];
    }
#endif
    CHECK(std::abs(omp_sum - 1536.0) < 1e-9);
}

} // namespace

int main() {
    test_bin_io();
    test_timer();
    test_memory();
    test_cli_build_target_and_exit_codes();
    test_cli_parsing_and_defaults();
    test_cli_strict_rejections();
    test_cli_compatibility_matrix();
    test_openmp_and_simd_guards();

    if (g_failures > 0) {
        std::cerr << "[FAIL] test_common finished with " << g_failures
                  << " failure(s)\n";
        return 1;
    }
    std::cout << "[PASS] test_common ("
              << cli::to_string(cli::current_build_target()) << ")\n";
    return 0;
}
