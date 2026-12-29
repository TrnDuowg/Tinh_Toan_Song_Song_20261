# Thực nghiệm A1 — Tích vô hướng của hai vectơ

Đã chạy 102 cấu hình, 102 lượt pilot, 102 lượt warmup và 714 lượt đo hợp lệ. Sai số tương đối lớn nhất trong warmup và đo chính thức là 1.457e-15. Tham chiếu long double kết hợp Kahan khớp giá trị tính độc lập bằng số hữu tỷ trên các đầu vào binary64, sau khi làm tròn về double.

Máy 13th Gen Intel(R) Core(TM) i7-13620H, 10 lõi vật lý, 16 luồng logic, 15.64 GiB RAM, Windows-11-10.0.26100-SP0. Máy cắm AC và dùng chế độ Balanced khi đo. Trình biên dịch g++ (Rev7, Built by MSYS2 project) 16.2.0. Phiên bản MS-MPI 10.1.12498.52.

## Trung vị thời gian tính toán thấp nhất

| N | Tuần tự (s) | Tuần tự + SIMD (s) | Tăng tốc SIMD | Reduction (p, s) | MPI (p, s) |
|---:|---:|---:|---:|---:|---:|
| 1,000,000 | 0.00055154 | 0.00041555 | 1.327253 | 16, 0.00026261 | 10, 0.00015691 |
| 10,000,000 | 0.00752980 | 0.00626200 | 1.202459 | 6, 0.00544930 | 10, 0.00513330 |
| 100,000,000 | 0.08198910 | 0.06195600 | 1.323344 | 12, 0.04916340 | 8, 0.04804130 |

## Ảnh hưởng của kích thước và cách cộng dồn

Mỗi thời gian bên dưới là trung vị của cấu hình nhanh nhất trong nhóm tương ứng.

- N = 1,000,000. False Sharing đạt 0.00055364 s tại p = 16, Padding đạt 0.00044343 s tại p = 16 và Reduction đạt 0.00026261 s tại p = 16. Tỷ số thời gian False Sharing/Padding là 1.249. MPI có trung vị tính toán thấp hơn trong cặp Reduction và MPI, với tỷ số thời gian 1.674. Hai khoảng Q1–Q3 của hai cấu hình tốt nhất tách nhau.

- N = 10,000,000. False Sharing đạt 0.00581490 s tại p = 16, Padding đạt 0.00546680 s tại p = 12 và Reduction đạt 0.00544930 s tại p = 6. Tỷ số thời gian False Sharing/Padding là 1.064. MPI có trung vị tính toán thấp hơn trong cặp Reduction và MPI, với tỷ số thời gian 1.062. Hai khoảng Q1–Q3 của hai cấu hình tốt nhất giao nhau.

- N = 100,000,000. False Sharing đạt 0.05477360 s tại p = 16, Padding đạt 0.05291950 s tại p = 12 và Reduction đạt 0.04916340 s tại p = 12. Tỷ số thời gian False Sharing/Padding là 1.035. MPI có trung vị tính toán thấp hơn trong cặp Reduction và MPI, với tỷ số thời gian 1.023. Hai khoảng Q1–Q3 của hai cấu hình tốt nhất giao nhau.

Khi N tăng 100 lần, thời gian tính toán tốt nhất tăng Tuần tự 148.65 lần, Tuần tự + SIMD 149.09 lần, OpenMP Reduction 187.21 lần, MPI 306.17 lần. Với N nhỏ nhất, thời gian mỗi lượt tính toán là trung bình của 10 lần lặp trên cùng cặp vectơ. Với hai N còn lại, mỗi lượt tính toán chạy một lần. Số lần lặp và khả năng tái sử dụng cache cần được tính đến khi so sánh theo N.

## Chi phí MPI_Reduce và phạm vi đo

- N = 1,000,000. Ở p = 10 tối ưu theo tính toán, trung vị MPI_Reduce là 0.00003641 s (23.20% của trung vị tính toán). Tỷ lệ lớn nhất theo p quan sát được là 32.44% tại p = 16.
  - Khởi tạo và tính toán. Reduction p = 8, 0.00183628 s. MPI p = 16, 0.00096383 s.
  - Toàn bộ chương trình. Reduction p = 16, 0.01516500 s. MPI p = 2, 0.05651260 s.
- N = 10,000,000. Ở p = 10 tối ưu theo tính toán, trung vị MPI_Reduce là 0.00058470 s (11.39% của trung vị tính toán). Tỷ lệ lớn nhất theo p quan sát được là 34.70% tại p = 16.
  - Khởi tạo và tính toán. Reduction p = 6, 0.01732030 s. MPI p = 10, 0.01657560 s.
  - Toàn bộ chương trình. Reduction p = 6, 0.05542950 s. MPI p = 2, 0.09808070 s.
- N = 100,000,000. Ở p = 8 tối ưu theo tính toán, trung vị MPI_Reduce là 0.00161830 s (3.37% của trung vị tính toán). Tỷ lệ lớn nhất theo p quan sát được là 23.13% tại p = 16.
  - Khởi tạo và tính toán. Reduction p = 12, 0.16892160 s. MPI p = 12, 0.16681350 s.
  - Toàn bộ chương trình. Reduction p = 12, 0.49229590 s. MPI p = 8, 0.50131890 s.

Timer tính toán MPI lấy thời gian dài nhất trong các rank, chia cho reps, và bao gồm MPI_Reduce cộng kết quả. Timer khởi tạo lấy thời gian cấp phát và điền dữ liệu dài nhất trong các rank. MPI_MAX tổng hợp số đo sau khi cả hai timer đã dừng. Timer Reduce gồm cả thời gian rank 0 chờ các tiến trình khác. Tỷ lệ trong bảng là tỷ số của hai trung vị. Tổng khởi tạo và tính toán bằng một lần khởi tạo cộng thời gian tính toán trung bình trên mỗi lần lặp. Thời gian toàn chương trình bao gồm khởi động tiến trình, tất cả lần lặp, kiểm chứng và kết thúc. MPI kiểm chứng bằng cách sinh lại dữ liệu trên rank 0, còn các bản kia đọc hai vectơ đã cấp phát. So sánh toàn chương trình vì thế phản ánh cả hai cách kiểm chứng.

## Hiệu suất vượt 1 và giới hạn diễn giải

Mỗi dòng xét một mốc mà hiệu suất từ trung vị vượt 1. Số lượt vượt 1, khoảng Q1–Q3 và hai nửa đợt lấy từ tỷ lệ ghép theo vòng.
- Tuần tự + SIMD, N = 1,000,000, p = 1, mốc tuần tự. Hiệu suất 1.327253, vượt 1 trong 6/7 vòng, Q1–Q3 [1.262771, 1.511352], hai nửa đợt 1.322488 và 1.293201.
- Tuần tự + SIMD, N = 10,000,000, p = 1, mốc tuần tự. Hiệu suất 1.202459, vượt 1 trong 6/7 vòng, Q1–Q3 [1.064152, 1.253361], hai nửa đợt 1.181103 và 1.169486.
- OpenMP Reduction, N = 10,000,000, p = 1, mốc tuần tự. Hiệu suất 1.005676, vượt 1 trong 5/7 vòng, Q1–Q3 [0.975541, 1.039321], hai nửa đợt 1.017673 và 0.975541.
- Tuần tự + SIMD, N = 100,000,000, p = 1, mốc tuần tự. Hiệu suất 1.323344, vượt 1 trong 7/7 vòng, Q1–Q3 [1.060995, 1.471173], hai nửa đợt 1.448762 và 1.060995.
- OpenMP Reduction, N = 100,000,000, p = 1, mốc tuần tự. Hiệu suất 1.116127, vượt 1 trong 3/7 vòng, Q1–Q3 [0.939678, 1.077531], hai nửa đợt 0.921518 và 1.001923.
- MPI, N = 100,000,000, p = 1, mốc tuần tự. Hiệu suất 1.093862, vượt 1 trong 6/7 vòng, Q1–Q3 [1.021361, 1.144951], hai nửa đợt 1.065936 và 1.033438.
Mọi cấu hình p > 1 có hiệu suất từ trung vị không vượt 1 với cả hai mốc.

Ở p = 1, tỷ lệ so với tuần tự phản ánh khác biệt giữa các phiên bản.
Tỷ số IQR/trung vị tính toán lớn nhất là 61.27% ở Padding, N = 10,000,000, p = 8. Tỷ số cực đại/trung vị lớn nhất là 2.891 ở Tuần tự, N = 1,000,000, p = 1.

Bộ số liệu mô tả một đợt đo trên một máy. Các khoảng Q1–Q3 mô tả độ phân tán trong đợt. Việc chọn p có trung vị nhỏ nhất dùng chính mẫu đo, nên các cấu hình có kết quả gần nhau có thể đổi thứ hạng ở đợt độc lập. Mốc tuần tự dùng cờ biên dịch khác với các bản song song, nên tăng tốc theo mốc tuần tự kết hợp hiệu ứng số worker và hiệu ứng phiên bản. Cache, bộ lập lịch và các lõi P/E có thể ảnh hưởng kết quả. Băng thông hiệu dụng dùng 16N byte chia cho thời gian tính toán. Peak RSS MPI là tổng đỉnh riêng từng rank, có thể đạt ở các thời điểm khác nhau.

## Tệp và lệnh tái lập

- `raw.csv` chứa cả warmup và lượt đo. `pilot.jsonl` lưu pilot riêng. `attempts.jsonl` lưu lệnh, thứ tự thực tế, stdout, stderr và thời gian wall.
- `matrix.json` lưu lịch seed cố định. `metadata.json` lưu môi trường, cờ biên dịch, affinity, độ phân giải timer và mã băm tệp. `quality.json` lưu kết quả đối chiếu.
- `summary.csv`, `comparison.csv`, `fastest.csv` và `superlinear.csv` giữ số liệu đầy đủ độ chính xác. `tables/` và `tables.tex` chứa bảng báo cáo. `figures/` có PDF vector và PNG 300 DPI. `logs/` chứa log dựng và kiểm thử.
- Runner, phần tổng hợp và hai thay đổi tái sử dụng nằm trong `scripts/run_a1_final_unified.py`, `scripts/summarize_a1_final_unified.py`, `scripts/run_a1_official.py` và `scripts/run_a1_mpi_extended.py`.

Lịch đo xáo trộn độc lập 102 cấu hình ở mỗi vòng bằng seed 20261226. Pilot dùng seed 20261227. Q1 và Q3 dùng nội suy tuyến tính theo chỉ số từ 0 đến n − 1. Độ lệch chuẩn dùng mẫu số n − 1. Khi trung vị bằng nhau, `fastest.csv` ưu tiên p nhỏ hơn trong cùng phiên bản. `tables.tex` dùng các gói `float` và `booktabs`.

Chạy từ thư mục gốc trên máy thực nghiệm với GCC UCRT64, mingw32-make, MS-MPI, Python, psutil và Matplotlib.

```powershell
python -B scripts/run_a1_final_unified.py
python -B scripts/summarize_a1_final_unified.py results/a1_final_7runs_20261228_000436_776033
```

Khi tái đo, dùng thư mục mới do runner in ra làm đối số cho lệnh tổng hợp. Các bài kiểm thử và kiểm tra bản xuất dùng lệnh được ghi tại `logs/verification.log`.
