# Bài tập lớn Tính toán song song (TTSS 20261)

Dự án thực hiện theo yêu cầu học phần **Tính toán song song (kỳ 2026.1)**, sử dụng **C++17 + OpenMP** trên môi trường **Linux / WSL2**.

- **Bài A1 (chung):** Tính tích vô hướng 2 vector (tuần tự, tuần tự SIMD, và các phương án OpenMP: `false_sharing`, `padded`, `reduction`).
- **Bài A2 (Chủ đề 6):** K-means song song hóa bước gán cụm và cập nhật tâm; đối chiếu các phương án xử lý tranh chấp (`critical`, `atomic`, `thread_local`, `fused_padded_simd`), phương pháp khởi tạo (`Forgy` vs `K-means++`) và chất lượng hội tụ (`SSE`).

## Thành viên nhóm
- **Thành viên 1:** Dương (`TrnDuowg`)
- **Thành viên 2:** Quỳnh Anh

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
3. Với bài đo thực nghiệm trên Windows + WSL2, chạy biên dịch và benchmark trong phân vùng Linux ext4 của WSL2 (không chạy trực tiếp trên `/mnt/f/`).

## Hướng dẫn tái lập
*(Sẽ được cập nhật đầy đủ các lệnh `make`, tải/tiền xử lý dữ liệu, chạy kiểm thử và tái tạo biểu đồ trong quá trình phát triển từ GĐ 1–GĐ 5.)*
