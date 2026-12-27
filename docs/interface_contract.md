# Hợp đồng giao diện hệ thống (Interface Contract — `T02`)

Tài liệu này là chuẩn giao diện duy nhất giữa mã nguồn C++17/OpenMP/MPI (`src/common/`, `src/dot/`, `src/kmeans/`), bộ kiểm thử (`tests/`), và các script Python (`scripts/prepare_kaggle.py`, `scripts/gen_large_synthetic.py`, `scripts/run_benchmarks.py`, `scripts/plot_results.py`). Mọi thay đổi ở ranh giới dữ liệu nhị phân, tham số CLI, cấu trúc `Config`/`Result` hoặc lược đồ CSV/JSON phải được cập nhật tại đây trước khi sửa mã.

---

## 1. Kiểu dữ liệu cơ sở & Quy chuẩn biên dịch

- **Kiểu số thực tính toán:** Bắt buộc dùng `double` (`IEEE 754 binary64`, `8` byte, `static_assert(sizeof(double) == 8)`).
- **Kiểu chỉ số & kích thước mảng:** Bắt buộc dùng `std::uint64_t` hoặc `std::size_t` cho toàn bộ chỉ số phần tử (`N`, `D`, `K`) và phép tính offset byte (`i * D + d`). Cấm dùng `int` 32-bit cho chỉ số tuyến tính để tránh tràn số khi `N = 1e8` hoặc tính kích thước byte > 2 GB.
- **Thứ tự byte (Endianness):** `little-endian` chuẩn x86_64 (`<` trong Python `struct`, kiểm tra biên dịch `#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__)` báo `#error`).
- **Quy ước biên dịch:**
  - Chuẩn ngôn ngữ: `-std=c++17`, bật `-Wall -Wextra -Werror`, **cấm tuyệt đối `-ffast-math`** để giữ nguyên hành vi chuẩn IEEE 754 (`NaN`/`Inf`, thứ tự cộng rõ ràng).
  - **Sáu target build** trong `Makefile` (`mingw32-make` trên Windows MSYS2 UCRT64; `make` trên Linux CI), kèm hai target kiểm thử (`test`, `test_mpi`):
    - `seq`: `-std=c++17 -O3 -fno-tree-vectorize -Wall -Wextra -Werror` *(không bật `-fopenmp` và `-fopenmp-simd`)*.
    - `seq_simd`: `-std=c++17 -O3 -march=native -fopenmp-simd -Wall -Wextra -Werror` *(chỉ SIMD, không liên kết `libgomp`)*.
    - `omp`: `-std=c++17 -O3 -march=native -fopenmp -Wall -Wextra -Werror`.
    - `mpi`: biên dịch thuần đơn tiến trình mỗi rank (không liên kết `-fopenmp`) bằng `-std=c++17 -O3 -march=native -Wall -Wextra -Werror` liên kết `-lmsmpi` trên Windows MSYS2 UCRT64 (gói `ucrt64/mingw-w64-ucrt-x86_64-msmpi`) hoặc `mpicxx` trên Linux CI, sinh `bin/mpi/dot_mpi_cli` và `bin/mpi/kmeans_mpi_cli`. *(Lưu ý môi trường Windows: thư mục `C:\msys64\ucrt64\bin` phải đứng đầu `PATH` trước các công cụ cài sẵn khác chứa DLL trùng tên; khi chạy `mpiexec -n <p>` cần cài sẵn Microsoft MPI Runtime `Microsoft.msmpi`)*.
    - `debug`: `-std=c++17 -O0 -g -D_GLIBCXX_DEBUG -fopenmp -Wall -Wextra -Werror` *(kiểm tra biên và gỡ lỗi cục bộ trên Windows)*.
    - `asan` *(chỉ chạy trên Linux / GitHub Actions CI)*: `-std=c++17 -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fopenmp -Wall -Wextra -Werror`.
    - `test`: biên dịch và chạy `bin/test/test_dot` + `bin/test/test_kmeans`; trong `Makefile`, tệp `*_seq.cpp` luôn biên dịch bằng cờ `seq` (`-fno-tree-vectorize`), `*_seq_simd.cpp` luôn bằng cờ `seq_simd` (`-fopenmp-simd`), và `*_omp.cpp` + file test bằng cờ `omp` (`-fopenmp`) để đối chiếu trực tiếp mọi biến thể trong cùng một lượt chạy test mà không lẫn cờ tối ưu.
    - `test_mpi`: biên dịch `bin/test/test_mpi` bằng cờ `mpi` và chạy qua `mpiexec -n 2` và `mpiexec -n 4` khi môi trường đã có `mpiexec`.
  - Trên Windows (`_WIN32`), mọi lệnh liên kết dùng thêm `-lpsapi` để gọi `GetProcessMemoryInfo` (target `mpi` dùng `-lpsapi -lmsmpi`).
  - Mọi lời gọi hàm OpenMP (`omp_set_num_threads`, `omp_set_schedule`) và chỉ thị `#pragma omp parallel` phải bọc trong `#ifdef _OPENMP`; chỉ thị `#pragma omp simd` bọc trong `#if defined(_OPENMP) || defined(_OPENMP_SIMD)` để target `seq` và `mpi` không dính lỗi `-Wunknown-pragmas`.

### Ma trận tương thích Build Target & CLI
| Build Target (`bin/<target>/`) | Biến thể `dot_cli` / `dot_mpi_cli` hợp lệ | Biến thể `kmeans_cli` / `kmeans_mpi_cli` hợp lệ | Cho phép `--init-omp 1` | Ràng buộc `--threads` |
| :--- | :--- | :--- | :---: | :--- |
| `seq` | `seq` | `seq` | Không (mã thoát `2`) | Bắt buộc `1` (`!= 1` trả mã `2`) |
| `seq_simd` | `seq_simd` | `seq_simd` | Không (mã thoát `2`) | Bắt buộc `1` (`!= 1` trả mã `2`) |
| `omp`, `debug`, `asan` | `omp_false_sharing` (`omp_fs`), `omp_padded`, `omp_reduction` | `omp_critical`, `omp_atomic`, `omp_thread_local`, `omp_fused_padded_simd` | Có (`0` hoặc `1`) | `>= 1` |
| `mpi` | `mpi` | `mpi` | Không (mã thoát `2`) | Số tiến trình lấy từ `mpiexec -n <p>` (`MPI_Comm_size`); nếu truyền `--threads` khác `1` và khác `comm_size` trả mã `2` |

---

## 2. Định dạng tệp nhị phân chuẩn (`.bin` — Header 24 byte)

Mọi dữ liệu ma trận đầu vào cho Bài A2 (`prepare_kaggle.py`, `gen_large_synthetic.py`, và `data/sample/*.bin`) dùng chung một định dạng `.bin` mở bằng chế độ nhị phân (`std::ios::binary` trong C++, `"rb"`/`"wb"` trong Python).

### 2.1. Bố cục Header 24 byte
| Offset (byte) | Kích thước (byte) | Kiểu C++ | Kiểu Python `struct` | Tên trường | Giá trị hợp lệ / Quy ước |
| :-: | :-: | :--- | :--- | :--- | :--- |
| `0..3` | `4` | `char[4]` | `4s` | `magic` | Đúng 4 byte ASCII `b"TTSS"` (`0x54, 0x54, 0x53, 0x53`) |
| `4..7` | `4` | `std::uint32_t` | `I` | `version` | `1` |
| `8..15` | `8` | `std::uint64_t` | `Q` | `num_points` (`N`) | Số điểm dữ liệu (`N >= 1`) |
| `16..23` | `8` | `std::uint64_t` | `Q` | `num_dims` (`D`) | Số chiều mỗi điểm (`D >= 1`) |

Format gói đầy đủ trong Python: `struct.Struct("<4sIQQ")` (`24` byte).
Kiểm tra tĩnh bắt buộc trong `src/common/bin_io.hpp`:
```cpp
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
```

### 2.2. Hàm đọc `bin_io::load_matrix` & Kiểm tra toàn vẹn
Chữ ký chuẩn:
```cpp
struct MatrixData {
    std::uint64_t n = 0ULL;
    std::uint64_t d = 0ULL;
    std::vector<double> data; // kích thước n * d, row-major
};

MatrixData load_matrix(const std::string& path,
                       std::uint64_t limit_n = 0ULL,
                       std::uint64_t limit_d = 0ULL);
```
Quy tắc thực thi và kiểm tra theo đúng thứ tự:
1. Mở tệp ở chế độ `std::ios::binary`; nếu không mở được hoặc lỗi `std::filesystem` -> ném lỗi I/O (CLI trả mã `1`).
2. Đọc `24` byte header và kiểm tra kích thước tệp vật lý >= `24` byte.
3. Kiểm tra `std::memcmp(h.magic, "TTSS", 4) == 0`, `h.version == 1`, `h.num_points >= 1`, `h.num_dims >= 1`, chống tràn `h.num_points <= UINT64_MAX / h.num_dims` và `(h.num_points * h.num_dims) <= (UINT64_MAX - 24ULL) / sizeof(double)`, và kiểm tra `file_size == 24ULL + h.num_points * h.num_dims * sizeof(double)`. Nếu sai -> ném `BinFormatError` (CLI trả mã `3`).
4. Kiểm tra cắt lát: `if (limit_n > h.num_points || limit_d > h.num_dims)` -> ném `std::invalid_argument` (CLI trả mã `2`). Đặt `eff_n = (limit_n == 0ULL) ? h.num_points : limit_n`, `eff_d = (limit_d == 0ULL) ? h.num_dims : limit_d`. Chỉ cấp phát `eff_n * eff_d` phần tử `double`: nếu `eff_d == h.num_dims`, đọc liên tiếp `eff_n * eff_d` phần tử; nếu `eff_d < h.num_dims`, đọc từng hàng `eff_d` phần tử và nhảy qua `(h.num_dims - eff_d) * sizeof(double)` byte còn lại của hàng.
5. Quét toàn bộ `eff_n * eff_d` phần tử vừa nạp: nếu có bất kỳ phần tử nào `!std::isfinite(val)` (`NaN`/`Inf`) -> ném `BinFormatError` (CLI trả mã `3`).

### 2.3. Quy chuẩn tiền xử lý `prepare_kaggle.py` & `gen_large_synthetic.py`
1. **`scripts/prepare_kaggle.py` (dữ liệu UCI / Kaggle *SUSY*):**
   - **Cờ CLI:** `--raw-csv` (mặc định `data/raw/SUSY.csv.gz`), `--out-dir` (mặc định `data/processed`), `--seed` (mặc định `42`), `--sample-out` (tùy chọn xuất mẫu `< 1 MB` vào `data/sample/susy_sample.bin`).
   - **Quy trình tất định:** Đọc `SUSY.csv.gz` (`header=None`), bỏ cột `0` nhãn phân lớp, giữ đúng `18` cột đặc trưng số (`lepton_1_pT` .. `cos_theta_r1`), kiểm tra không có `NaN`/`Inf`/ô rỗng (nếu có -> thoát lỗi khác `0`).
   - **Chuẩn hóa Z-score duy nhất:** Tính `mean` và `std` với `ddof=0` (`numpy.std(arr, axis=0, ddof=0)`) **một lần trên toàn bộ tập `5,000,000` dòng sạch**, lưu `dataset`, `N`, `D`, `seed`, `features`, `mean`, `std`, `sha256` vào `data/processed/susy_stats.json`. Nếu cột có `std <= 1e-12`, gán cột chuẩn hóa bằng `0.0`.
   - **Trộn & cắt lát:** Trộn toàn cục 1 lần bằng `rng = np.random.default_rng(seed); perm = rng.permutation(len(arr))`. Xuất bản đầy đủ (`N=5000000, D=18`) cùng các bản cắt sẵn từ tiền tố `[:N, :D]` (`N = {100k, 500k, 1M}`, `D = {4, 8, 12}` tại `N=1M`) qua `np.ascontiguousarray(sub, dtype="<f8")`, kiểm tra `np.isfinite(sub).all()` trước khi ghi `.bin` 24-byte header (`<4sIQQ`).
2. **`scripts/gen_large_synthetic.py` (dữ liệu tổng hợp cho test biên, `E08` & dự phòng):**
   - **Cờ CLI:** `--dist` (`uniform` | `skewed`), `--n` (mặc định `1000000`), `--d` (mặc định `12`), `--k` (mặc định `32`), `--std` (mặc định `0.8`), `--seed` (mặc định `42`), `--out` (bắt buộc).
   - **Phân phối:**
     - `uniform`: chia đều $\approx N/K$ điểm mỗi cụm, tâm cụm lấy mẫu đều $\mathcal{U}(-10, 10)^D$, điểm lấy mẫu $\mathcal{N}(c_k, \sigma^2 I_D)$, sau đó trộn toàn cục theo `seed`.
     - `skewed`: trọng số cụm phân bổ lệch theo luật lũy thừa $w_k \propto 1 / (k + 1)$ chuẩn hóa về tổng `1.0` (cụm `0` rất lớn để tạo tranh chấp lệch cụm trong `E08`), các bước còn lại giống `uniform`.
   - Kiểm tra `np.isfinite(...).all()` và ghi `.bin` chuẩn 24-byte header bằng `np.ascontiguousarray(..., dtype="<f8")`.

---

## 3. Ranh giới đo thời gian & Bộ nhớ (`src/common/`)

### 3.1. Bộ đếm thời gian (`src/common/timer.hpp`)
- Dùng duy nhất `std::chrono::steady_clock`, quy đổi sang mili-giây `double` (`std::chrono::duration<double, std::milli>`). Cấm dùng `std::clock()`.
- **Bài A1 (`dot`):**
  - `t_io_ms = 0.0`.
  - `t_init_ms`: Thời gian cấp phát và điền giá trị cho `a`, `b`. Với `seq` và `seq_simd`, khởi tạo tuần tự. Với `omp_*`, khởi tạo song song theo `threads` và `schedule` (`first-touch`). Với `mpi`, mỗi rank cấp phát và điền dải cục bộ cân bằng sau barrier đầu pha. Lấy thời gian lớn nhất giữa các rank. Barrier và kiểm tra lỗi cấp phát nằm ngoài vùng đo.
  - `t_compute_ms`: Trung bình trên một lần lặp tích vô hướng. Với `mpi`, mỗi rank đo toàn bộ vòng lặp sau barrier đầu pha, gồm tính cục bộ và `MPI_Reduce(..., MPI_SUM, 0, MPI_COMM_WORLD)` mỗi lần lặp. Lấy thời gian lớn nhất giữa các rank rồi chia cho `reps`. Phép `MPI_Reduce` với `MPI_MAX` tổng hợp thời gian hai pha sau khi cả hai timer đã dừng.
  - `t_comm_ms` của A1 MPI: trung bình thời gian rank 0 ở trong phép `MPI_Reduce` cộng kết quả, gồm thời gian chờ nếu có. Khoản này đã nằm trong `t_compute_ms`.
  - `t_total_ms = t_init_ms + t_compute_ms`.
- **Bài A2 (`kmeans`):**
  - `t_io_ms`: Thời gian gọi `bin_io::load_matrix` (với `mpi`, chỉ rank `0` đọc tệp `.bin`).
  - `t_init_ms`: Thời gian khởi tạo `K` tâm (`init_forgy` hoặc `init_kmeanspp`) bắt đầu sau khi ma trận đã nằm trên RAM và kết thúc ngay trước vòng Lloyd `iter = 1`. Riêng `mpi`: bao gồm chọn `K` tâm ban đầu trên rank `0`, phân chia đều `N/p` điểm qua `MPI_Scatterv` (dùng cùng công thức phân đoạn `N/p` cân bằng) và phát `K * D` tâm ban đầu tới mọi rank bằng `MPI_Bcast`, kết thúc tại `MPI_Barrier`.
  - **Phân tách `t_assign_ms`, `t_update_ms` & `t_comm_ms` (cấm tuyệt đối gọi `steady_clock::now()` bên trong vòng lặp `i = 0..N-1`):**
    - `seq`, `seq_simd`, `omp_critical`, `omp_atomic`, `omp_thread_local`: Đều tổ chức thành **2 pha tách biệt mỗi vòng lặp**: Pha 1 (gán cụm ghi `labels[i]`, đếm `changed_points`) đo vào `t_assign_ms`; Pha 2 (cộng dồn/cập nhật tâm mới theo đúng chiến lược từng biến thể + xử lý cụm rỗng + tính SSE) đo vào `t_update_ms`; `t_comm_ms = 0.0`.
    - `omp_fused_padded_simd`: Pha 1 hợp nhất gán cụm, cập nhật `labels[i]`/`changed_points` và cộng dồn vào bộ đệm riêng theo luồng (`alignas(64)`) đo vào `t_assign_ms`; Pha 2 gộp bộ đệm các luồng thành tâm mới + xử lý cụm rỗng + tính SSE đo vào `t_update_ms`; `t_comm_ms = 0.0`.
    - `mpi`: Mỗi vòng lặp thực thi 3 phần đo cộng dồn theo rank `0`: (1) gán cụm cục bộ trên `[start_r, end_r)` đo vào `t_assign_ms`; (2) giao tiếp tập thể `MPI_Allreduce` gộp `local_sums` (`K * D`), `local_counts` (`K`), `local_changed` (`1`), và `local_sse` (`1`, sau khi cập nhật `c_new`) đo vào `t_comm_ms` (biểu diễn thời gian truyền thông `t_comm_allreduce`); (3) cộng dồn cục bộ + cập nhật `c_new` + tính `local_sse` theo `c_new` đo vào `t_update_ms`.
  - `t_compute_ms`: Thời gian bọc ngoài toàn bộ vòng lặp Lloyd (`t_compute_ms >= t_assign_ms + t_update_ms + t_comm_ms`).
  - `t_total_ms = t_io_ms + t_init_ms + t_compute_ms`.
  - **Nguyên tắc chống nhiễu I/O (`T17`):** Lịch sử `SSE` theo từng vòng chỉ lưu vào `std::vector<KMeansIterStat>` trên RAM (rank `0` đối với `mpi`) trong suốt vòng lặp và chỉ ghi ra tệp `--sse-log` **sau khi `t_compute_ms` đã dừng**.

### 3.2. Đo Peak RSS (`src/common/memory.hpp`)
- Trả về `std::uint64_t peak_rss_bytes`:
  - Windows (`#ifdef _WIN32`): `GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))` $\rightarrow$ `pmc.PeakWorkingSetSize`.
  - Linux (`#elif defined(__linux__)`): đọc dòng `VmHWM:` từ `/proc/self/status` (`kB * 1024ULL`), dự phòng `getrusage(RUSAGE_SELF)` (`ru_maxrss * 1024ULL`).
- Gọi hàm đo `peak_rss_bytes` ngay sau khi kết thúc `t_compute_ms`, trước khi giải phóng bộ đệm dữ liệu lớn. Với biến thể `mpi`, mỗi tiến trình đo `local_peak_rss` rồi dùng `MPI_Reduce(..., MPI_SUM, 0, MPI_COMM_WORLD)` để rank `0` ghi nhận **tổng Peak RSS của toàn bộ `p` tiến trình**.

---

## 4. Hợp đồng cấu trúc dữ liệu & Bất biến thuật toán

### 4.1. Bài A1 — Tích vô hướng (`src/dot/dot_types.hpp`)
```cpp
enum class DotVariant {
    Seq,
    SeqSimd,
    OmpFalseSharing,
    OmpPadded,
    OmpReduction,
    Mpi
};

enum class OmpScheduleKind {
    Static,
    Dynamic,
    Guided
};

struct DotConfig {
    DotVariant variant = DotVariant::Seq;
    std::uint64_t n = 1000000ULL;
    int threads = 1;
    OmpScheduleKind schedule = OmpScheduleKind::Static;
    int chunk = 0; // >= 0; 0 = mặc định của OpenMP runtime
    std::uint32_t reps = 1U; // >= 1; dùng > 1 khi N nhỏ nằm trong cache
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
```
- **Hàm sinh vector xác định (`0 <= i < N`):**
  - `a[i] = 1.0 + static_cast<double>(i % 1024ULL) * 1e-3`
  - `b[i] = 0.5 + static_cast<double>((i * 7ULL + 3ULL) % 512ULL) * 1e-3`
- **Băng thông hiệu dụng:** `bandwidth_gbps = (t_compute_ms > 0.0) ? (2.0 * static_cast<double>(n) * sizeof(double)) / (t_compute_ms * 1e6) : 0.0;`
- **Kiểm chứng (`verify == true`):** Tính `ref_ld` bằng `long double` + cộng bù **Kahan**; `rel_error = std::abs(static_cast<long double>(value) - ref_ld) / std::max(1.0L, std::abs(ref_ld))`, ngưỡng đạt chuẩn **`rel_error < 1e-11`**. Khi `verify == false`, đặt `ref_value = 0.0`, `rel_error = 0.0`.
- **Biên `N = 0`:** Hợp lệ; trả `value = 0.0`, `ref_value = 0.0`, `rel_error = 0.0`, `bandwidth_gbps = 0.0`, mã thoát `0`.

### 4.2. Bài A2 — K-means (`src/kmeans/kmeans_types.hpp`)
```cpp
enum class KMeansVariant {
    Seq,
    SeqSimd,
    OmpCritical,
    OmpAtomic,
    OmpThreadLocal,
    OmpFusedPaddedSimd,
    Mpi
};

enum class InitMethod {
    Forgy,
    KMeansPP
};

enum class KMeansRunMode {
    FixedIter,
    Tol
};

struct KMeansIterStat {
    std::uint32_t iter = 0; // 1-based sau mỗi vòng Lloyd
    double sse = 0.0;
    std::uint64_t changed_points = 0ULL;
    double iter_ms = 0.0;
};

struct KMeansConfig {
    KMeansVariant variant = KMeansVariant::Seq;
    InitMethod init_method = InitMethod::Forgy;
    bool init_parallel = false;
    KMeansRunMode mode = KMeansRunMode::FixedIter;
    std::string input_path;
    std::uint64_t limit_n = 0ULL; // 0 = cả tệp; >0 và <= N_file
    std::uint64_t limit_d = 0ULL; // 0 = cả tệp; >0 và <= D_file
    std::uint64_t k = 32ULL;      // 1 <= k <= N
    std::uint32_t max_iter = 20U; // >= 1
    double tol = 1e-6;            // >= 0.0 và isfinite
    std::uint64_t seed = 42ULL;
    int threads = 1;              // >= 1
    OmpScheduleKind schedule = OmpScheduleKind::Static;
    int chunk = 0;                // >= 0
    bool record_sse_history = true;
};

struct KMeansResult {
    std::uint64_t n = 0ULL;
    std::uint64_t d = 0ULL;
    std::uint64_t k = 0ULL;
    std::uint32_t iters_done = 0U;
    bool converged = false;
    double final_sse = 0.0;
    double t_io_ms = 0.0;
    double t_init_ms = 0.0;
    double t_assign_ms = 0.0;
    double t_update_ms = 0.0;
    double t_comm_ms = 0.0; // > 0 cho kmeans_mpi (t_comm_allreduce); 0.0 cho seq/omp_*
    double t_compute_ms = 0.0;
    double t_total_ms = 0.0;
    double ms_per_iter = 0.0; // (iters_done > 0) ? t_compute_ms / iters_done : 0.0
    std::uint64_t peak_rss_bytes = 0ULL;
    std::vector<std::uint64_t> labels; // luôn có đủ N phần tử cho mọi biến thể
    std::vector<double> centroids;     // K * D (row-major)
    std::vector<KMeansIterStat> history;
};
```

**Bất biến thuật toán & thứ tự thực thi bắt buộc cho mọi biến thể A2:**
1. **Khởi tạo trước vòng lặp:** Đặt `labels.assign(N, std::numeric_limits<std::uint64_t>::max())` để vòng `iter = 1` luôn ghi nhận `changed_points == N` (kể cả khi `K == 1`).
2. **Thứ tự mỗi vòng Lloyd `iter = 1..max_iter`:**
   - *(a) Gán cụm:* Tính bình phương khoảng cách Euclid $d^2(x_i, c_{\text{old},k}) = \sum_{j=0}^{D-1} (x_{i,j} - c_{\text{old},k,j})^2$ (không lấy `sqrt`), quét `k = 0..K-1` và cập nhật khi `dist < best_dist` (`<` ngặt để hòa luôn chọn **`k` nhỏ nhất**). Mọi biến thể (kể cả `OmpFusedPaddedSimd`) phải cập nhật đầy đủ `labels[i]` và `changed_points`.
   - *(b) Cập nhật tâm & xử lý cụm rỗng:* Tính tâm mới `c_new[k]`; nếu `count[k] == 0`, giữ nguyên `c_new[k] = c_old[k]` (không chia cho `0`).
   - *(c) Tính `curr_sse`:* Luôn đánh giá `curr_sse = sum_{i=0}^{N-1} ||x_i - c_new[labels[i]]||^2` theo tâm mới **`c_new`** sau khi hoàn tất cập nhật tâm ở vòng đó, giúp mọi biến thể (`seq` và `omp_*`) so khớp nhất quán.
   - *(d) Ghi `KMeansIterStat{iter, curr_sse, changed_points, iter_ms}`* vào RAM và kiểm tra điều kiện dừng:
     - `FixedIter`: không dừng sớm, chạy đủ `max_iter` vòng (`converged = false`).
     - `Tol`: đặt `converged = true` và dừng nếu `changed_points == 0` **HOẶC** (`iter >= 2` và `std::abs(prev_sse - curr_sse) / std::max(1.0, prev_sse) <= tol`). Nếu tới `max_iter` vẫn chưa thỏa -> dừng với `converged = false`.
3. **Lập lịch OpenMP động theo CLI:** Gọi `omp_set_schedule(kind, chunk)` và dùng `schedule(runtime)` trên các vòng song song chịu điều khiển schedule.
4. **Khởi tạo tâm:**
   - `Forgy`: Dùng `std::mt19937_64(seed)` rút đúng `K` chỉ số điểm không lặp trong `[0, N)` bằng thuật toán chọn mẫu Floyd/Fisher-Yates một phần.
   - `KMeansPP`: Duy trì `std::vector<uint8_t> chosen(N, 0)`. Chọn điểm đầu tiên đều ngẫu nhiên bằng `rng`, đánh dấu `chosen[idx] = 1`, cập nhật `min_dist_sq[N]`. Nếu `total_dist_sq <= 0.0` (mọi điểm còn lại trùng với tâm đã chọn), chọn đều ngẫu nhiên từ tập các chỉ số chưa được chọn (`chosen[i] == 0`) — không bao giờ chia cho `0` hoặc chọn trùng chỉ số.
5. **Kiểm chứng đúng đắn & Trường hợp biên:**
   - Lỗi tham số (`K == 0`, `K > N`, `N == 0`, `D == 0`, `max_iter < 1`, `!std::isfinite(tol) || tol < 0.0`, `threads < 1`, `chunk < 0`) $\rightarrow$ ném `std::invalid_argument` (CLI trả mã `2`).
   - Trường hợp biên hợp lệ: `K = 1`, `K = N`, `N < threads`, cụm rỗng (`count == 0`), cụm lệch kích thước.
   - Tiêu chuẩn kiểm tra song song vs tuần tự (`T22`): khi cấp **cùng tâm khởi tạo ban đầu** ở chế độ `FixedIter` (`max_iter = 20`), `|SSE_par - SSE_seq| / std::max(1.0, SSE_seq) < 1e-6`. *(Lưu ý: `init_parallel = true` có thể chọn tâm ban đầu hơi khác `init_parallel = false` tại các điểm xác suất biên do thứ tự cộng dấu phẩy động, nên phần kiểm tra đẳng thức tính toán Lloyd truyền cùng tâm khởi tạo; còn `Tol` cho phép khác số vòng dừng khi điểm biên đổi cụm).*

---

## 5. Hợp đồng dòng lệnh CLI & Mã thoát

Các tệp thực thi biên dịch vào `bin/<target>/`: `dot_cli`, `kmeans_cli` (và `bin/mpi/dot_mpi_cli`, `bin/mpi/kmeans_mpi_cli`, thêm hậu tố `.exe` trên Windows). Bộ phân tích CLI (`src/common/cli.hpp`) chấp nhận đồng thời cả dạng `--flag value` và `--flag=value` cho mọi cờ có giá trị, cùng cờ boolean đứng riêng `--json`. Với biến thể `mpi`, **chỉ rank `0`** xuất `--json` ra `stdout` hoặc ghi `--sse-log` để không làm nhiễu đầu ra JSON.

### 5.1. Tham số CLI của `dot_cli` & `dot_mpi_cli`
| Cờ | Kiểu | Bắt buộc / Mặc định | Mô tả |
| :--- | :--- | :--- | :--- |
| `--variant` | string | Bắt buộc | `seq` \| `seq_simd` \| `omp_false_sharing` \| `omp_fs` \| `omp_padded` \| `omp_reduction` \| `mpi` |
| `--n` | uint64 | Mặc định `1000000` | Độ dài vector `N` (`N >= 0`) |
| `--threads` | int | Mặc định `1` | Số luồng OpenMP (`seq`/`seq_simd` bắt buộc `1`; `mpi` lấy từ `MPI_Comm_size`, nếu truyền khác `1` và khác `comm_size` trả mã `2`) |
| `--schedule` | string | Mặc định `static` | `static` \| `dynamic` \| `guided` (bỏ qua trên `mpi`, xuất `"mpi"` ở JSON/CSV) |
| `--chunk` | int | Mặc định `0` | Kích thước chunk (`>= 0`). Với kernel `omp_reduction`, một đơn vị lịch là một khối 4096 phần tử (khối cuối có thể ngắn hơn). Pha khởi tạo và hai kernel OpenMP còn lại vẫn lập lịch theo từng phần tử. |
| `--reps` | uint32 | Mặc định `1` | Số lần lặp tính nội tại để lấy trung bình `t_compute_ms` (`>= 1`) |
| `--verify` | 0\|1 | Mặc định `1` | `1` = kiểm chứng Kahan `long double`; `0` = bỏ qua bước kiểm chứng |
| `--json` | flag | Mặc định tắt | In 1 đối tượng JSON duy nhất ra `stdout` (rank `0` với MPI) |

### 5.2. Tham số CLI của `kmeans_cli` & `kmeans_mpi_cli`
| Cờ | Kiểu | Bắt buộc / Mặc định | Mô tả |
| :--- | :--- | :--- | :--- |
| `--input` | path | Bắt buộc | Đường dẫn tệp `.bin` chuẩn 24-byte header |
| `--variant` | string | Bắt buộc | `seq` \| `seq_simd` \| `omp_critical` \| `omp_atomic` \| `omp_thread_local` \| `omp_fused_padded_simd` \| `mpi` |
| `--k` | uint64 | Bắt buộc | Số cụm `K` (`1 <= K <= N`) |
| `--n` | uint64 | Mặc định `0` (cả file) | Số điểm sử dụng (`<= N_file`) |
| `--d` | uint64 | Mặc định `0` (cả file) | Số chiều sử dụng (`<= D_file`) |
| `--init` | string | Mặc định `forgy` | `forgy` \| `kmeanspp` |
| `--init-omp` | 0\|1 | Mặc định `0` | `1` = chạy song song bước cập nhật khoảng cách của `kmeanspp` (`mpi` cấm `1`) |
| `--mode` | string | Mặc định `fixed_iter` | `fixed_iter` \| `tol` |
| `--max-iter` | uint32 | Mặc định `20` | Số vòng lặp tối đa (`>= 1`) |
| `--tol` | double | Mặc định `1e-6` | Ngưỡng hội tụ (`>= 0.0`, dùng khi `--mode tol`) |
| `--seed` | uint64 | Mặc định `42` | Seed cố định cho khởi tạo tâm |
| `--threads` | int | Mặc định `1` | Số luồng OpenMP (`seq`/`seq_simd` bắt buộc `1`; `mpi` xuất `MPI_Comm_size`, nếu truyền khác `1` và khác `comm_size` trả mã `2`) |
| `--schedule` | string | Mặc định `static` | `static` \| `dynamic` \| `guided` (bỏ qua trên `mpi`, xuất `"mpi"` ở JSON/CSV) |
| `--chunk` | int | Mặc định `0` | Kích thước chunk (`>= 0`) |
| `--sse-log` | path | Tùy chọn | Ghi CSV thô lịch sử vòng lặp (`iter,sse,changed_points,iter_ms`) sau khi tính xong (rank `0` với MPI) |
| `--json` | flag | Mặc định tắt | In 1 đối tượng JSON duy nhất ra `stdout` (rank `0` với MPI) |

**Thứ tự gọi `--sse-log` trong `main_kmeans.cpp` / `main_kmeans_mpi.cpp` (`T17`):** chỉ khi `!opts.sse_log_path.empty()` (và `rank == 0` với MPI), gọi `ttss_kmeans::write_sse_log(opts.sse_log_path, res.history)` (`src/kmeans/sse_log.hpp`) **sau khi** runner đã trả về `res` (tức `t_compute_ms` đã dừng) và **trước khi** in `--json`. Ghi thất bại ném `std::runtime_error` → mã thoát `1`, không in JSON. Tệp ghi đè (`trunc`), xuống dòng LF, locale `C`, `sse` và `iter_ms` in `17` chữ số có nghĩa (`max_digits10`) để đọc lại đúng từng bit; giá trị không hữu hạn bị từ chối trước khi mở tệp.

### 5.3. Quy ước Exit Code
- `0`: Thành công (`OK`).
- `1`: Lỗi hệ thống / mở hoặc ghi tệp thất bại (kể cả `--sse-log`) / cấp phát bộ nhớ thất bại.
- `2`: Sai tham số CLI hoặc vi phạm ma trận build-target / ràng buộc tham số (`K > N`, `K == 0`, `max_iter < 1`, `chunk < 0`, `threads != 1` trên `seq`/`seq_simd`, `limit_n > N_file`, `limit_d > D_file`).
- `3`: Dữ liệu `.bin` sai magic/version/kích thước hoặc chứa `NaN`/`Inf`.

---

## 6. Lược đồ đầu ra JSON & CSV (`results/`)

Thư mục kết quả: `results/raw/`, `results/raw/sse/`, `results/summary/`, `results/figures/`. Mọi giá trị boolean trong CSV ghi dưới dạng `0` hoặc `1`; các biến môi trường `OMP_PROC_BIND` / `OMP_PLACES` nếu không đặt trong shell ghi `"unset"`. Đối với lượt chạy `mpi`: cột `threads` lưu số tiến trình `p` (`MPI_Comm_size`), còn `omp_proc_bind`, `omp_places` và `schedule` ghi `"mpi"`, `chunk` ghi `0`. Quy ước `run_idx`: `0` cho lượt chạy nháp (`is_warmup = 1`), `1..7` cho các lượt đo chính thức (`is_warmup = 0`).

### 6.1. JSON đơn dòng từ CLI (`--json`)
`dot_cli --json`:
```json
{
  "problem": "A1-Dot",
  "variant": "omp_reduction",
  "n": 10000000,
  "threads": 8,
  "schedule": "static",
  "chunk": 0,
  "reps": 1,
  "t_io_ms": 0.0,
  "t_init_ms": 14.231,
  "t_compute_ms": 2.415,
  "t_total_ms": 16.646,
  "bandwidth_gbps": 66.253,
  "value": 12345678.901234,
  "ref_value": 12345678.901234,
  "rel_error": 1.2e-15,
  "peak_rss_bytes": 161234944
}
```
`kmeans_cli --json`:
```json
{
  "problem": "A2-KMeans",
  "variant": "omp_fused_padded_simd",
  "init_method": "kmeanspp",
  "init_parallel": true,
  "mode": "fixed_iter",
  "max_iter": 20,
  "tol": 1e-6,
  "schedule": "static",
  "chunk": 0,
  "n": 1000000,
  "d": 12,
  "k": 32,
  "threads": 8,
  "seed": 42,
  "iters_done": 20,
  "converged": false,
  "t_io_ms": 18.420,
  "t_init_ms": 95.110,
  "t_assign_ms": 142.300,
  "t_update_ms": 3.120,
  "t_comm_ms": 0.0,
  "t_compute_ms": 146.050,
  "t_total_ms": 259.580,
  "ms_per_iter": 7.3025,
  "final_sse": 9876543.210987,
  "peak_rss_bytes": 214958080
}
```

### 6.2. Lược đồ CSV chuẩn (`results/raw/` & `results/summary/`)
1. **CSV thô Bài A1 (`results/raw/a1_dot_runs.csv`):**
   `exp_id,machine_id,variant,n,threads,omp_proc_bind,omp_places,schedule,chunk,reps,run_idx,is_warmup,t_io_ms,t_init_ms,t_compute_ms,t_total_ms,bandwidth_gbps,value,ref_value,rel_error,peak_rss_bytes,status,git_commit,compiler,flags,timestamp_utc`
2. **CSV thô Bài A2 (`results/raw/a2_kmeans_runs.csv`):**
   `exp_id,machine_id,dataset,bin_sha256,variant,init_method,init_parallel,mode,max_iter,tol,schedule,chunk,n,d,k,threads,omp_proc_bind,omp_places,seed,run_idx,is_warmup,iters_done,converged,t_io_ms,t_init_ms,t_assign_ms,t_update_ms,t_comm_ms,t_compute_ms,t_total_ms,ms_per_iter,final_sse,rel_sse_diff_seq,peak_rss_bytes,status,git_commit,compiler,flags,timestamp_utc`
   - **Quy ước `TIMEOUT` (trần `120s` cho `E07`):** Khi `run_benchmarks.py` ngắt tiến trình quá `120s`, ghi `status = TIMEOUT` và **để trống `""`** các cột kết quả không đo xong (`iters_done` tới `peak_rss_bytes`) để không làm sai lệch phép tính median.
   - **Quy ước `rel_sse_diff_seq`:** Chỉ tính ở `mode == fixed_iter` khi tồn tại bản ghi `seq` cùng `(exp_id, dataset, n, d, k, init_method, init_parallel=0, seed)`; các trường hợp khác (`tol`, `TIMEOUT`, chưa có `seq` tương ứng) để trống `""`.
3. **CSV lịch sử SSE theo vòng lặp:**
   - `kmeans_cli --sse-log <tmp>` xuất 4 cột cốt lõi `iter,sse,changed_points,iter_ms`.
   - `run_benchmarks.py` bổ sung siêu dữ liệu và lưu thành tệp duy nhất `results/raw/sse/<exp_id>_<dataset>_<variant>_<init>_p<threads>_s<seed>_r<run_idx>.csv` (không bao giờ ghi đè nhau) với lược đồ:
     `exp_id,dataset,variant,init_method,init_parallel,seed,n,d,k,threads,schedule,chunk,run_idx,iter,sse,changed_points,iter_ms`
4. **CSV tổng hợp thống kê (`results/summary/`):**
   Loại bỏ dòng `is_warmup == 1`, tính trên các dòng `OK`:
   - **`results/summary/a1_summary.csv`:** Nhóm theo `(exp_id, machine_id, variant, n, threads, schedule, chunk)`, xuất các cột:
     `exp_id,machine_id,variant,n,threads,schedule,chunk,num_runs,t_compute_median_ms,t_compute_min_ms,t_compute_max_ms,t_compute_iqr_ms,t_compute_std_ms,bandwidth_median_gbps,speedup_vs_seq_median,speedup_vs_seq_simd_median,efficiency_vs_seq_median,cost_median,peak_rss_max_mib,status`
   - **`results/summary/a2_summary.csv`:** Nhóm theo `(exp_id, machine_id, dataset, variant, init_method, init_parallel, mode, max_iter, tol, schedule, chunk, n, d, k, threads)`, xuất các cột:
     `exp_id,machine_id,dataset,variant,init_method,init_parallel,mode,max_iter,tol,schedule,chunk,n,d,k,threads,num_runs,t_io_median_ms,t_init_median_ms,t_assign_median_ms,t_update_median_ms,t_comm_median_ms,t_compute_median_ms,t_compute_min_ms,t_compute_max_ms,t_compute_iqr_ms,t_compute_std_ms,ms_per_iter_median,iters_done_median,final_sse_median,speedup_vs_seq_median,speedup_vs_seq_simd_median,efficiency_vs_seq_median,cost_median,peak_rss_max_mib,status`
   - Trong cả hai bảng summary: `cost_median = t_compute_median_ms * threads`; nếu trong nhóm có bất kỳ lượt đo nào bị `TIMEOUT` (hoặc `num_runs == 0`), đặt `status = TIMEOUT` (hoặc `PARTIAL_TIMEOUT`) và để trống `""` các cột thống kê hiệu năng chưa đủ điều kiện tính.
5. **Tệp metadata cấu hình máy (`results/raw/machine_<machine_id>.json`):**
   `run_benchmarks.py` nhận `--machine-id` (ví dụ `a1_i7` trên máy Quỳnh Anh và `a2_i5_13420h` trên máy Dương) và ghi JSON gồm: `machine_id`, `os`, `cpu_model`, `physical_cores`, `logical_threads`, `ram_gb`, `compiler`, `openmp_macro`, `flags_by_target`, `python_version`, `git_commit`, `captured_at_utc`.

---

## 7. Danh sách tệp nguồn & script tuân thủ hợp đồng

- `Makefile`
- `src/common/bin_io.hpp`, `src/common/timer.hpp`, `src/common/memory.hpp`, `src/common/cli.hpp`
- `src/dot/dot_types.hpp`, `src/dot/dot_variants.hpp`, `src/dot/dot_seq.cpp`, `src/dot/dot_seq_simd.cpp`, `src/dot/dot_omp.cpp`, `src/dot/dot_mpi.cpp`, `src/dot/main_dot.cpp`, `src/dot/main_dot_mpi.cpp`
- `src/kmeans/kmeans_types.hpp`, `src/kmeans/kmeans_variants.hpp`, `src/kmeans/sse_log.hpp`, `src/kmeans/kmeans_init.cpp`, `src/kmeans/kmeans_seq.cpp`, `src/kmeans/kmeans_seq_simd.cpp`, `src/kmeans/kmeans_omp.cpp`, `src/kmeans/kmeans_mpi.cpp`, `src/kmeans/main_kmeans.cpp`, `src/kmeans/main_kmeans_mpi.cpp`
- `scripts/prepare_kaggle.py`, `scripts/gen_large_synthetic.py`, `scripts/run_benchmarks.py`, `scripts/plot_results.py`
- `tests/test_dot.cpp`, `tests/test_kmeans.cpp`, `tests/test_mpi.cpp`

---

## 8. Bảng ánh xạ thí nghiệm OFAT (`E01–E18`)

- **Bài A1 (`E01–E04`, `E17`, chạy trên máy chuẩn A1 của Quỳnh Anh, `1 nháp + 7 đo`, riêng OpenMP đặt `OMP_PROC_BIND=close`, `OMP_PLACES=cores`):**
  - `E01`: `N = 1e6`, `p = 1..lõi vật lý..SMT`, 5 biến thể (`seq`, `seq_simd`, `omp_false_sharing`, `omp_padded`, `omp_reduction`).
  - `E02`: `N = 1e7`, `p = 1..lõi vật lý..SMT`, 5 biến thể.
  - `E03`: `N = 1e8` hoặc `5e7` (theo ngưỡng RAM máy A1 ở `T04`), `p = 1..lõi vật lý..SMT`, 5 biến thể + `Peak RSS`.
  - `E04`: `N` lớn nhất của `E03`, đối chiếu trực tiếp `omp_false_sharing` với `omp_padded`.
  - `E17` *(mở rộng MPI tinh gọn)*: `N = 1e7`, `p = 1..lõi vật lý..SMT` tiến trình (`mpiexec -n p`), đối chiếu trực tiếp `dot_mpi` (`MPI_Reduce(..., MPI_SUM, 0)`) với `dot_seq` và `dot_omp_reduction`, kèm tổng `Peak RSS` của `p` tiến trình.
- **Bài A2 (`E05–E15`, `E18`, chạy trên máy chuẩn A2 `i5-13420H` của Dương, dữ liệu *SUSY* `5M x 18` trừ `E08` có thêm `skewed` từ `gen_large_synthetic.py`):**
  - `E05`: `N = 5M`, `D = 18`, `K = 32`, `fixed_iter = 20`, `p = 1..8..12` (`seq`, `seq_simd`, `omp_thread_local`, `omp_fused_padded_simd`).
  - `E06`: `N = 100k`, `D = 18`, `K = 32`, `fixed_iter = 20`, `p = p_opt` (`omp_critical`, `omp_atomic`, `omp_thread_local`, `omp_fused_padded_simd`).
  - `E07`: `N = 1M`, `D = 18`, `K = 32`, `p = p_opt`, trần `120s` (nếu vượt hạ xuống `5` iter với `>= 5` lượt hoặc ghi `TIMEOUT`).
  - `E08`: `N = 1M`, `D = 18`, `K = 32`, lịch `static`, `dynamic(1024)`, `guided(1024)` trên cả dữ liệu đều và dữ liệu `skewed` (`omp_thread_local`, `omp_fused_padded_simd`).
  - `E09–E11`: Quét `N = {100k, 1M, 5M}`, `D = 18`, `K = 32`, `p = p_opt` (`seq`, `seq_simd`, `omp_thread_local`, `omp_fused_padded_simd`).
  - `E12`: Quét `D = {4, 8, 12, 18}`, `N = 1M`, `K = 32`, `p = p_opt`.
  - `E13`: Quét `K = {8, 32, 128}`, `N = 1M`, `D = 18`, `p = p_opt` + đối chiếu `Peak RSS`.
  - `E14`: Tốc độ `init_kmeanspp` tuần tự vs song song ở `N = {100k, 5M}`, `K = {32, 128}`, `D = 18`, `p = 1` và `p = p_opt`.
  - `E15`: Chất lượng hội tụ (`mode = tol`, `tol = 1e-6`, `max_iter = 100`), `N = 1M`, `D = 18`, `K = 32`, `5` seeds, so sánh `forgy` và `kmeanspp` (`seq`, `omp_fused_padded_simd`), xuất `--sse-log`.
  - `E18` *(mở rộng MPI tinh gọn)*: cấu hình neo `N = 1M, D = 18, K = 32, fixed_iter = 20` và thêm mốc `K = 128` với `p = {1, 2, 4, 8}` tiến trình (`mpiexec -n p`), đối chiếu trực tiếp `kmeans_mpi` (chia đều `N/p` điểm, `MPI_Bcast` tâm ban đầu, `MPI_Allreduce` cộng gộp tâm/bộ đếm/SSE và đo tách `t_comm_ms`, cộng tổng `Peak RSS` toàn `p` tiến trình) với `kmeans_seq`, `omp_thread_local` và `omp_fused_padded_simd`.

### 8.1. Cấu hình máy chuẩn đo thực nghiệm (`T04`)

| Tham số | Máy A1 (`a1_i7` — Quỳnh Anh) | Máy A2 (`a2_i5_13420h` — Dương) |
| :--- | :--- | :--- |
| **Model** | `GIGABYTE GAMING A16 CVH` | *(Theo `README.md`)* |
| **CPU** | `13th Gen Intel(R) Core(TM) i7-13620H` | `13th Gen Intel(R) Core(TM) i5-13420H` (`4 P-core + 4 E-core`) |
| **Số lõi / luồng** | `10` lõi vật lý / `16` luồng logic | `8` lõi vật lý / `12` luồng logic |
| **Cache** | `L2 = 9,728 KB` (`9.5 MB`), `L3 = 24,576 KB` (`24 MB`) | `L2 = 7,168 KB` (`7 MB`: `5 MB` P-core + `2 MB` E-core), `L3 = 12,288 KB` (`12 MB`) |
| **RAM** | `1 × 16 GiB` Micron DDR5-5600 (chạy ở `5200 MT/s`, single-channel); OS thấy `16,395,496 KB` (≈ `15.64 GiB`); trống lúc đo `5,929,236 KB` (≈ `5.65 GiB`) | `15.73 GB` |
| **Hệ điều hành** | `Microsoft Windows 11 Home Single Language` 64-bit (`Version 10.0.26100`, `Build 26100`) | `Microsoft Windows 11 Home Single Language` 64-bit (Build `26300`) |
| **Trình biên dịch & OpenMP** | `g++ 16.2.0` (MSYS2 UCRT64, `C:\msys64\ucrt64\bin`) + `libgomp 16.2.0-7` (`_OPENMP=202111`), `GNU Make 4.4.1` (`mingw32-make`) | `g++ 16.2.0` (MSYS2 UCRT64) + `libgomp 16.2.0-7` (`_OPENMP=202111`), `GNU Make 4.4.1` (`mingw32-make`) |
| **MPI đối chiếu** | Cần cài SDK MS-MPI MSYS2 (`mingw-w64-ucrt-x86_64-msmpi`) + MS-MPI Runtime (`mpiexec`) cho `E17` | Đã cài `ucrt64/mingw-w64-ucrt-x86_64-msmpi 10.1.1-27` (`-lmsmpi`) + Microsoft MPI Runtime `10.1.12498.52` |
| **Python** | `Python 3.13.15` | `Python 3.14.3` |
| **Ghi chú biên lớn** | `E03` (`A1`): `N = 1e8` (2 vector `double` ≈ `1.6 GB`) khả thi khi tắt app nền; dự phòng `N = 5e7` (≈ `800 MB`) nếu RAM trống hẹp | `E11` (`A2`): toàn bộ `5M × 18` (≈ `720 MB`), đủ dư dả cho cả bản `kmeans_mpi` `8` tiến trình |
