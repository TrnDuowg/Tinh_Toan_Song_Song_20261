# Hướng dẫn làm việc nhóm và quy chuẩn code

Tài liệu này quy định quy trình Git, cách viết commit, chuẩn biên dịch C++17/OpenMP và kiểm thử chung cho Dương và Quỳnh Anh. (Bảng tổng hợp đóng góp nộp bài xem riêng tại [CONTRIBUTIONS.md](../CONTRIBUTIONS.md).)

## 1. Quy trình nhánh Git và Pull Request
- Nhóm dùng 3 nhánh: `main` (nhánh chuẩn chạy được và qua test), `duong`, `quynhanh`.
- Không push trực tiếp lên `main`. Mỗi thành viên làm trên nhánh cá nhân và mở Pull Request (PR) vào `main` sau mỗi 1–2 đầu việc nhỏ.
- Khi gộp PR vào `main`, dùng **Create a merge commit** (không dùng Squash Merge để giữ nguyên lịch sử và tác giả từng commit theo yêu cầu mục B.1).
- Trước khi bắt đầu task mới, đồng bộ nhánh cá nhân với `main`:
  ```bash
  git fetch origin
  git merge origin/main
  ```

## 2. Quy ước viết Commit Message
Mỗi commit chỉ nên gói gọn một thay đổi rõ ràng, tiêu đề ngắn dưới 72 ký tự theo mẫu:

```text
<type>: <nội dung ngắn gọn, nêu thẳng việc đã làm>
```

Các loại `type` sử dụng:
- `feat`: thêm chức năng, thuật toán hoặc biến thể song song mới
- `fix`: sửa lỗi logic, lỗi biên dịch hoặc race condition
- `perf`: tối ưu hóa bộ nhớ, cache hoặc tốc độ chạy
- `test`: thêm hoặc cập nhật bộ kiểm thử
- `bench`: thêm script chạy đo đạc, xử lý kết quả hoặc vẽ biểu đồ
- `docs`: cập nhật README, thiết kế PCAM, đặc tả giao diện, báo cáo
- `chore`: cấu hình build, `.gitignore`, dọn dẹp kho mã nguồn

Ví dụ hợp lệ:
- `docs: add binary header and cli contract`
- `feat: implement thread-local k-means update pass`
- `test: check empty cluster handling and nan bounds`

## 3. Quy chuẩn viết code và biên dịch (C++17 + OpenMP)
- **Kiểu dữ liệu và chỉ số:** Dùng `double` (`float64`) cho dữ liệu tính toán; dùng `uint64_t` hoặc `size_t` cho toàn bộ chỉ số mảng lớn và phép tính kích thước byte.
- **Tách riêng cờ biên dịch theo target:**
  - `seq`: biên dịch với `-O3 -fno-tree-vectorize` (không dùng `-fopenmp`).
  - `seq_simd`: biên dịch với `-O3 -march=native -fopenmp-simd` (không liên kết `libgomp`).
  - `omp`: biên dịch với `-O3 -march=native -fopenmp`.
  - `debug`: biên dịch trên Windows với `-O0 -g -D_GLIBCXX_DEBUG` để kiểm tra biên container và gỡ lỗi (`make asan` với `-fsanitize=address,undefined` chỉ chạy trên môi trường Linux / GitHub Actions CI do MinGW-w64 trên MSYS2 không đi kèm sẵn `libasan`/`libubsan`).
  - Bắt buộc bật `-Wall -Wextra -Werror` và **không bật `-ffast-math`** để giữ nguyên kiểm tra `NaN`/`Inf` theo chuẩn IEEE 754.
- **An toàn OpenMP:** Mọi khối `#pragma omp parallel` phải khai báo `default(none)` và liệt kê tường minh biến `shared`/`private`/`reduction`. Đo thời gian bằng `std::chrono::steady_clock`, không dùng `std::clock()`.
- **Tính đọc hiểu:** Viết hàm gọn, đặt tên biến rõ nghĩa; tránh viết tắt khó hiểu hoặc lồng biểu thức điều kiện phức tạp.

## 4. Kiểm tra trước khi mở PR
1. Mã nguồn biên dịch sạch không lỗi, không cảnh báo trên các target liên quan.
2. Chạy đạt `mingw32-make test` và `mingw32-make debug` trên Windows (kèm `make asan` trên Linux/CI nếu có thay đổi quản lý bộ nhớ C/C++).
3. Kiểm tra `git status` không sót file dữ liệu lớn (`data/raw/`, `data/processed/`, `*.bin` ngoài `data/sample/`), không chứa `kaggle.json`, `.env*` hay tệp tham khảo ngoài.
4. Điền đầy đủ mẫu mô tả Pull Request và cập nhật mục mới vào [AI_USAGE.md](../AI_USAGE.md) đúng vùng của mình (`D<số>` cho Dương ở Phần A; `QA<số>` cho Quỳnh Anh ở Phần B) nếu có sử dụng AI hỗ trợ.
5. Mọi số liệu, bảng và biểu đồ đưa vào `results/` phải được sinh trực tiếp từ phép đo thật qua `scripts/plot_results.py`, không chỉnh sửa thủ công.
