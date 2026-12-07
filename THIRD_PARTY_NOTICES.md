# Nguồn dữ liệu và thư viện bên ngoài (Third-Party Notices)

Tệp này ghi nhận nguồn gốc và giấy phép của các bộ dữ liệu và thư viện bên ngoài được sử dụng hoặc trích mẫu trong dự án.

## 1. Dữ liệu
- **Electric Motor Temperature** (`measures_v2.csv` và tệp mẫu rút gọn trong `data/sample/`)
  - **Tác giả / Nguồn:** Wilhelm Kirchgässner, Oliver Wallscheid, Joachim Böcker (Paderborn University), công bố trên Kaggle: https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature
  - **Giấy phép:** Creative Commons Attribution-ShareAlike 4.0 International (`CC BY-SA 4.0`).
  - **Phạm vi sử dụng:** Dùng cho thực nghiệm phân cụm K-means (bỏ cột `profile_id`, chuẩn hóa Z-score sang định dạng nhị phân `.bin` phục vụ đo hiệu năng và chất lượng hội tụ). Các tệp mẫu nhỏ trích xuất từ bộ dữ liệu này trong `data/sample/` tuân thủ điều khoản ghi nguồn và chia sẻ tương thích của `CC BY-SA 4.0`.

## 2. Công cụ và thư viện
- **C++17 Standard Library & OpenMP** (`g++ 16.2.0` / `libgomp` qua MSYS2 UCRT64 trên Windows 11): Sử dụng theo giấy phép GPL with GCC Runtime Library Exception của dự án GCC / MSYS2 (`BSD-3-Clause` cho trình cài đặt MSYS2).
- **Thư viện Python cho tiền xử lý và vẽ biểu đồ** (`numpy`, `pandas`, `matplotlib` trong `requirements.txt`): Dùng dưới giấy phép mã nguồn mở tương ứng (BSD / PSF).
