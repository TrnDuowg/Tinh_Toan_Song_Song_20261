# Bài tập lớn Tính toán song song (TTSS 20261)

Dự án học phần Tính toán song song (kỳ 2026.1), viết bằng C++17 + OpenMP kèm bản đối chiếu MPI (MS-MPI) trên Windows 11 (MSYS2 UCRT64 / MinGW-w64).

- Bài A1: tính tích vô hướng 2 vector (`seq`, `seq_simd`, OpenMP `false_sharing`, `padded`, `reduction`, và `dot_mpi` dùng `MPI_Reduce`).
- Bài A2: K-means song song (khởi tạo `Forgy` và `K-means++`, OpenMP `critical`, `atomic`, `thread_local`, `fused_padded_simd`, và `kmeans_mpi` dùng `MPI_Bcast` + `MPI_Allreduce`).

## Kết quả cuối cùng
- Bài A1: [results/a1_final_7runs_20261228_000436_776033/](results/a1_final_7runs_20261228_000436_776033/) (`README.md`, `bao_cao_ra_soat.md`, `raw.csv`, `summary.csv`, `figures/`, `tables/`).
- Bài A2: [results/summary/a2_tables.md](results/summary/a2_tables.md), [results/summary/a2_summary.csv](results/summary/a2_summary.csv), [results/raw/a2_kmeans_runs.csv](results/raw/a2_kmeans_runs.csv), [results/raw/sse/](results/raw/sse/) (140 CSV log hội tụ), [results/figures/](results/figures/) (13 PNG).

## Môi trường đo chuẩn
Hai bài đo trên hai máy Windows 11 MSYS2 UCRT64 riêng biệt (không gộp thời gian thô giữa hai CPU):

- Máy A1: Intel Core `i7-13620H` (10 lõi, 16 luồng), `15.64 GiB` RAM (DDR5-5200 single-channel), Windows 11 Build `26100`, `g++ 16.2.0`, `libgomp 16.2.0-7` (`_OPENMP=202111`), `GNU Make 4.4.1`, `Python 3.13.15`.
- Máy A2: `13th Gen Intel(R) Core(TM) i5-13420H` (8 lõi, 12 luồng: 4 P-core + 4 E-core), `15.73 GB` RAM, Windows 11 Home Build `26300`, `g++ 16.2.0`, `libgomp 16.2.0-7` (`_OPENMP=202111`), `GNU Make 4.4.1`, `Python 3.14.3`.
- Cờ biên dịch:
  - OpenMP: `-std=c++17 -O3 -march=native -Wall -Wextra -Werror -fopenmp` (không bật `-ffast-math`).
  - MPI: `mingw-w64-ucrt-x86_64-msmpi 10.1.1-27` (`-lmsmpi`, không liên kết `-fopenmp`) + Microsoft MPI Runtime `10.1.12498.52`.

## Cấu trúc thư mục
```text
.
├── .github/       # Workflow CI (ASan/UBSan + OpenMPI trên Linux) và mẫu PR
├── data/
│   ├── sample/    # Dữ liệu mẫu nhỏ (susy_sample.bin và 2 mẫu tổng hợp)
│   ├── raw/       # Dữ liệu gốc tải từ Kaggle (không commit)
│   └── processed/ # Dữ liệu .bin đã chuẩn hóa (không commit)
├── docs/          # Hợp đồng giao diện, thiết kế PCAM, hướng dẫn đóng góp
├── results/       # Kết quả A1 cuối (a1_final_7runs_*) và A2 (raw, summary, figures)
├── scripts/       # Script chuẩn bị dữ liệu, chạy benchmark A1/A2 và vẽ biểu đồ
├── src/
│   ├── common/    # Đọc/ghi .bin, timer (steady_clock), Peak RSS, CLI parser
│   ├── dot/       # Bài A1 (seq, seq_simd, OpenMP, MPI)
│   └── kmeans/    # Bài A2 (khởi tạo, seq, seq_simd, OpenMP, MPI, log SSE)
└── tests/         # Kiểm thử C++, MPI, CLI, benchmark và script vẽ biểu đồ
```

## Bộ dữ liệu (Bài A2)
- Tên: SUSY (Supersymmetry), `5,000,000` dòng x `18` đặc trưng số liên tục (bỏ cột nhãn `0`, chuẩn hóa Z-score sang `.bin`).
- Nguồn: https://www.kaggle.com/datasets/janus137/supersymmetry-dataset (giấy phép `CC BY 4.0`, chi tiết ở [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
- Mẫu nhỏ đi kèm: `data/sample/susy_sample.bin` (`2,000 x 18`, `288 KB`).
- Chuẩn bị dữ liệu lớn (khi đã tải `SUSY.csv.gz` vào `data/raw/`): `python scripts/prepare_kaggle.py`. Nếu không dùng Kaggle, có thể sinh dữ liệu tổng hợp bằng `python scripts/gen_large_synthetic.py`.

## Biên dịch và kiểm thử
Chạy trong MSYS2 UCRT64 (Windows) hoặc shell Linux có `g++` + OpenMP/OpenMPI (`make` thay cho `mingw32-make`):

```bash
mingw32-make all        # biên dịch seq, seq_simd, omp, mpi, debug
mingw32-make test       # chạy unit/integration test C++ (gồm bản debug)
mingw32-make test_mpi   # chạy kiểm thử MPI đa tiến trình
mingw32-make clean      # xóa thư mục build/bin
```

Trên Linux / GitHub Actions CI, chạy thêm `make test_asan` (AddressSanitizer + UndefinedBehaviorSanitizer).

Kiểm thử Python:

```bash
pip install -r requirements.txt
python tests/test_plot_results.py
python tests/test_kmeans_cli_and_bench.py
```

## Tái lập biểu đồ và đo đạc
- Vẽ lại biểu đồ và bảng A2 từ số liệu có sẵn (không cần đo lại):

```bash
python scripts/plot_results.py   # xuất results/figures/a2_*.png và results/summary/a2_tables.md
```

- Với A1, dùng `python scripts/plot_results.py --a1-dir <a1-dir> --a1-output <out-dir>`. Khi chạy lại đo A1 (`scripts/run_a1_final_unified.py`) trên Windows UCRT64 mà `libgomp` báo `Affinity not supported on this configuration`, đặt trước trong shell UCRT64 rồi truyền `--omp-env inherit`:

```bash
unset OMP_PLACES GOMP_CPU_AFFINITY
export OMP_PROC_BIND=false
```

## Quy trình Git
Nhóm làm việc trên 3 nhánh: `main`, `duong`, `quynhanh`. Thay đổi được phát triển trên nhánh riêng, review qua Pull Request và gộp vào `main`.
