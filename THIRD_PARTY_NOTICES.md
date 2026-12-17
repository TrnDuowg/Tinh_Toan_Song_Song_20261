# Nguồn dữ liệu và thư viện bên ngoài (Third-Party Notices)

Tệp này ghi nhận nguồn gốc và giấy phép của các bộ dữ liệu và thư viện bên ngoài được sử dụng hoặc trích mẫu trong dự án.

## 1. Dữ liệu
- **SUSY (Supersymmetry)** (`SUSY.csv.gz` và tệp mẫu rút gọn `data/sample/susy_sample.bin`)
  - **Tác giả / Nguồn:** Daniel Whiteson (2014), UCI Machine Learning Repository (`https://archive.ics.uci.edu/dataset/279/susy`), bản tải từ Kaggle: https://www.kaggle.com/datasets/janus137/supersymmetry-dataset.
  - **Giấy phép:** Creative Commons Attribution 4.0 International (`CC BY 4.0`).
  - **Phạm vi sử dụng:** Dùng cho thực nghiệm phân cụm K-means Bài A2 (`5,000,000` dòng $\times$ `18` đặc trưng số liên tục, bỏ cột `0` nhãn phân lớp, chuẩn hóa Z-score sang định dạng nhị phân `.bin` phục vụ đo hiệu năng và chất lượng hội tụ). Tệp mẫu nhỏ `data/sample/susy_sample.bin` (`2,000 x 18`, `288 KB`) trích xuất từ bộ dữ liệu này tuân thủ điều khoản ghi nguồn của `CC BY 4.0`.

## 2. Công cụ và thư viện
- **C++17 Standard Library & OpenMP** (`g++ 16.2.0` / `libgomp` qua MSYS2 UCRT64 trên Windows 11): Sử dụng theo giấy phép GPL with GCC Runtime Library Exception của dự án GCC / MSYS2 (`BSD-3-Clause` cho trình cài đặt MSYS2).
- **Thư viện Python cho tiền xử lý và vẽ biểu đồ** (`numpy`, `pandas`, `matplotlib` trong `requirements.txt`): Dùng dưới giấy phép mã nguồn mở tương ứng (BSD / PSF).
