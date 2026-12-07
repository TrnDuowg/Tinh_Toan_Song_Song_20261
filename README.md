# Bài tập lớn Tính toán song song (TTSS 20261)

Dự án thực hiện theo yêu cầu học phần **Tính toán song song (kỳ 2026.1)**, sử dụng **C++17 + OpenMP** trên môi trường **Windows 11 (MSYS2 UCRT64 / MinGW-w64)**.

- **Bài A1 (chung):** Tính tích vô hướng 2 vector (tuần tự, tuần tự SIMD, và các phương án OpenMP: `false_sharing`, `padded`, `reduction`).
- **Bài A2 (Chủ đề 6):** K-means song song hóa bước gán cụm và cập nhật tâm; đối chiếu các phương án xử lý tranh chấp (`critical`, `atomic`, `thread_local`, `fused_padded_simd`), phương pháp khởi tạo (`Forgy` vs `K-means++`) và chất lượng hội tụ (`SSE`).

## Môi trường đo chuẩn (Golden Machine)
Toàn bộ số liệu thực nghiệm chính thức được đo trên cùng một máy chuẩn để bảo đảm tính so sánh:
- **CPU:** `13th Gen Intel(R) Core(TM) i5-13420H` (8 lõi vật lý, 12 luồng logic; kiến trúc hybrid 4 P-core + 4 E-core)
- **RAM:** `15.73 GB`
- **Hệ điều hành:** `Microsoft Windows 11 Home Single Language` (64-bit, Build `26300`)
- **Trình biên dịch & OpenMP:** `g++ 16.2.0` (MSYS2 UCRT64, `mingw-w64-ucrt-x86_64-gcc`) + `libgomp 16.2.0-7` (OpenMP 5.1, `_OPENMP=202111`)
- **Công cụ build & Python:** `GNU Make 4.4.1` (`mingw32-make`), `Python 3.14.3`
- **Cờ biên dịch chuẩn:** `-std=c++17 -O3 -march=native -Wall -Wextra -Werror -fopenmp` (không bật `-ffast-math`)


## Cấu trúc thư mục
```text
.
├── docs/          # Đặc tả giao diện (.bin, CLI, CSV), thiết kế PCAM, báo cáo & slide
├── src/
│   ├── common/    # Timer (steady_clock), bin_io (24-byte header), Peak RSS, CLI parser
│   ├── dot/       # Mã nguồn Bài A1 (tuần tự, SIMD, OpenMP)
│   └── kmeans/    # Mã nguồn Bài A2 (khởi tạo, tuần tự, SIMD, 2-pass & 1-pass OpenMP)
├── tests/         # Bộ kiểm thử tính đúng đắn & biên (A1, A2)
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
