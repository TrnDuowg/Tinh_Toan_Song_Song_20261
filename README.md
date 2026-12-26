# Bài tập lớn Tính toán song song (TTSS 20261)

Dự án thực hiện theo yêu cầu học phần **Tính toán song song (kỳ 2026.1)**, sử dụng **C++17 + OpenMP** kèm **gói đối chiếu MPI tinh gọn (MS-MPI)** trên môi trường **Windows 11 (MSYS2 UCRT64 / MinGW-w64)**.

- **Bài A1 (chung):** Tính tích vô hướng 2 vector (tuần tự, tuần tự SIMD, các phương án OpenMP: `false_sharing`, `padded`, `reduction`, và bản đối chiếu `dot_mpi` dùng `MPI_Reduce`).
- **Bài A2 (Chủ đề 6):** K-means song song hóa bước gán cụm và cập nhật tâm; đối chiếu các phương án xử lý tranh chấp (`critical`, `atomic`, `thread_local`, `fused_padded_simd`), phương pháp khởi tạo (`Forgy` vs `K-means++`), chất lượng hội tụ (`SSE`), và bản đối chiếu `kmeans_mpi` (`MPI_Bcast` + `MPI_Allreduce`, đo tách `t_comm_ms` ở `K = 32` và `K = 128`).

## Môi trường đo chuẩn (Golden Machines)
Để tối ưu tiến độ, hai bài toán được đo độc lập trên hai máy chuẩn Windows 11 MSYS2 UCRT64 (không gộp/so sánh trực tiếp thời gian thô giữa hai CPU):
- **Máy A1 — Quỳnh Anh (đo trọn Bài A1 `E01–E04` & `E17` MPI):**
  - **CPU / RAM:** Intel Core `i7-13620H` (`10` lõi, `16` luồng), `15.64 GiB` (`1x16 GiB DDR5-5200 single-channel`), Windows 11 Build `26100`
  - **Công cụ:** `g++ 16.2.0` (MSYS2 UCRT64) + `libgomp 16.2.0-7` (`_OPENMP=202111`), `GNU Make 4.4.1`, `Python 3.13.15`
- **Máy A2 — Dương (đo trọn Bài A2 `E05–E16` & `E18` MPI):**
  - **CPU / RAM:** `13th Gen Intel(R) Core(TM) i5-13420H` (`8` lõi vật lý, `12` luồng logic: `4 P-core + 4 E-core`), `15.73 GB` RAM, Windows 11 Home Build `26300`
  - **Công cụ:** `g++ 16.2.0` (MSYS2 UCRT64, `mingw-w64-ucrt-x86_64-gcc`) + `libgomp 16.2.0-7` (`_OPENMP=202111`), `GNU Make 4.4.1`, `Python 3.14.3`
- **Cờ biên dịch & MPI chung:**
  - OpenMP: `-std=c++17 -O3 -march=native -Wall -Wextra -Werror -fopenmp` (không bật `-ffast-math`)
  - MPI đối chiếu: `ucrt64/mingw-w64-ucrt-x86_64-msmpi 10.1.1-27` (`-lmsmpi`, không liên kết `-fopenmp`) + Microsoft MPI Runtime `10.1.12498.52` (`mpiexec`)


## Cấu trúc thư mục
```text
.
├── docs/          # Đặc tả giao diện (.bin, CLI, CSV), thiết kế PCAM, báo cáo & slide
├── src/
│   ├── common/    # Timer (steady_clock), bin_io (24-byte header), Peak RSS, CLI parser
│   ├── dot/       # Mã nguồn Bài A1 (tuần tự, SIMD, OpenMP, MPI đối chiếu)
│   └── kmeans/    # Mã nguồn Bài A2 (khởi tạo, tuần tự, SIMD, OpenMP, MPI đối chiếu)
├── tests/         # Bộ kiểm thử tính đúng đắn & biên (A1, A2, MPI)
├── data/
│   ├── sample/    # Dữ liệu mẫu nhỏ (< 1 MB) phục vụ unit test (commit trong Git)
│   ├── raw/       # Dữ liệu gốc tải từ Kaggle (không commit)
│   └── processed/ # Dữ liệu .bin đã chuẩn hóa theo các mức N, D (không commit)
├── scripts/       # Script tiền xử lý Kaggle, sinh dữ liệu dự phòng, benchmark & vẽ biểu đồ
└── results/       # Kết quả CSV/JSON thô, bảng tổng hợp và biểu đồ sinh tự động
```

## Bộ dữ liệu chính (Kaggle)
- **Tên:** *Electric Motor Temperature* (`measures_v2.csv`, 1,330,000 dòng × 13 cột; bỏ cột `profile_id` còn 12 đặc trưng số thực liên tục).
- **Nguồn:** https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature
- **Giấy phép:** `CC BY-SA 4.0` (chi tiết trong [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
- Có kèm script sinh dữ liệu tổng hợp kích thước lớn (`scripts/gen_large_synthetic.py`, sẽ bổ sung ở GĐ 1) để tái lập mà không cần tài khoản Kaggle.

## Quy trình Git (3 nhánh: `main`, `duong`, `quynhanh`)
1. Không push trực tiếp lên `main`; mỗi thành viên làm việc trên nhánh riêng (`duong` hoặc `quynhanh`).
2. Sau mỗi 1–2 đầu việc nhỏ, mở Pull Request vào `main`, thành viên còn lại review và gộp bằng **Merge Commit** (không dùng Squash Merge để giữ nguyên lịch sử từng tài khoản).
3. Chạy biên dịch và đo thực nghiệm trực tiếp trên môi trường **MSYS2 UCRT64 (`mingw32-make`)** ở trạng thái cắm nguồn AC và tắt các ứng dụng chạy nền nặng để giữ kết quả ổn định.

## Hướng dẫn tái lập
*(Sẽ được cập nhật đầy đủ các lệnh `mingw32-make`, tải/tiền xử lý dữ liệu, chạy kiểm thử và tái tạo biểu đồ trong quá trình phát triển từ GĐ 1–GĐ 5.)*

### Affinity cho A1 trên Windows UCRT64

Khi cấu hình A1 yêu cầu `OMP_PROC_BIND=close` và `OMP_PLACES=cores`, harness
kiểm tra cấu hình có hiệu lực và mask CPU bằng một tiến trình thử `N=1` trước
khi thu lượt đo. `libgomp` UCRT64 trên máy A1 hiện báo
`Affinity not supported on this configuration`, nên preflight dừng lượt chạy.

Nếu nhóm duyệt đo không ghim trên máy này, cấu hình shell UCRT64 như sau rồi
truyền `--omp-env inherit` cho harness:

```bash
unset OMP_PLACES GOMP_CPU_AFFINITY
export OMP_PROC_BIND=false
```

CSV sẽ ghi `omp_proc_bind=false` và `omp_places=unset`. Dùng thư mục kết quả
riêng cho loạt này và mô tả lịch chạy do Windows quyết định. Nếu bắt buộc dùng
`close/cores`, cần một runtime hỗ trợ affinity, ưu tiên Linux native trên cùng
máy A1 nếu khả thi, rồi kiểm tra mask trước khi đo.

### Vẽ lại biểu đồ và bảng A2
Từ số liệu đã đo trong `results/`, không cần chạy lại benchmark:

```bash
pip install -r requirements.txt
python scripts/plot_results.py        # results/figures/a2_*.png và results/summary/a2_tables.md
python tests/test_plot_results.py     # kiểm tra script vẽ
```
