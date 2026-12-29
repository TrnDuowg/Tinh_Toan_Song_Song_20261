# Thực nghiệm A1 — Tích vô hướng của hai vectơ

Đã chạy 102 cấu hình, 102 lượt pilot, 102 lượt warmup và 2142 lượt đo hợp lệ. Sai số tương đối lớn nhất trong warmup và đo chính thức là 1.424e-15. Tham chiếu long double kết hợp Kahan khớp giá trị tính độc lập bằng số hữu tỷ trên các đầu vào binary64, sau khi làm tròn về double.

Máy 13th Gen Intel(R) Core(TM) i7-13620H, 10 lõi vật lý, 16 luồng logic, 15.64 GiB RAM, Windows-11-10.0.26100-SP0. Máy cắm AC và dùng chế độ Balanced khi đo. Trình biên dịch g++ (Rev7, Built by MSYS2 project) 16.2.0. Phiên bản MS-MPI 10.1.12498.52.

## Trung vị thời gian tính toán thấp nhất

| N | Tuần tự (s) | Tuần tự + SIMD (s) | Tăng tốc SIMD | Reduction (p, s) | MPI (p, s) |
|---:|---:|---:|---:|---:|---:|
| 1,000,000 | 0.00055886 | 0.00039622 | 1.410479 | 16, 0.00028113 | 12, 0.00012310 |
| 10,000,000 | 0.00761530 | 0.00654530 | 1.163476 | 4, 0.00538360 | 12, 0.00514000 |
| 100,000,000 | 0.07288860 | 0.05990830 | 1.216669 | 16, 0.04986070 | 16, 0.04892040 |

## Ảnh hưởng của kích thước và cách cộng dồn

Mỗi thời gian bên dưới là trung vị của cấu hình nhanh nhất trong nhóm tương ứng.

- N = 1,000,000. False Sharing đạt 0.00056727 s tại p = 16, Padding đạt 0.00043654 s tại p = 16 và Reduction đạt 0.00028113 s tại p = 16. Tỷ số thời gian False Sharing/Padding là 1.299. MPI có trung vị tính toán thấp hơn trong cặp Reduction và MPI, với tỷ số thời gian 2.284. Hai khoảng Q1–Q3 của hai cấu hình tốt nhất tách nhau.

- N = 10,000,000. False Sharing đạt 0.00571430 s tại p = 16, Padding đạt 0.00544370 s tại p = 12 và Reduction đạt 0.00538360 s tại p = 4. Tỷ số thời gian False Sharing/Padding là 1.050. MPI có trung vị tính toán thấp hơn trong cặp Reduction và MPI, với tỷ số thời gian 1.047. Hai khoảng Q1–Q3 của hai cấu hình tốt nhất giao nhau.

- N = 100,000,000. False Sharing đạt 0.05072680 s tại p = 16, Padding đạt 0.05143770 s tại p = 16 và Reduction đạt 0.04986070 s tại p = 16. Tỷ số thời gian False Sharing/Padding là 0.986. MPI có trung vị tính toán thấp hơn trong cặp Reduction và MPI, với tỷ số thời gian 1.019. Hai khoảng Q1–Q3 của hai cấu hình tốt nhất giao nhau.

Khi N tăng 100 lần, thời gian tính toán tốt nhất tăng Tuần tự 130.42 lần, Tuần tự + SIMD 151.20 lần, OpenMP Reduction 177.36 lần, MPI 397.40 lần. Với N nhỏ nhất, thời gian mỗi lượt tính toán là trung bình của 10 lần lặp trên cùng cặp vectơ. Với hai N còn lại, mỗi lượt tính toán chạy một lần. Số lần lặp và khả năng tái sử dụng cache cần được tính đến khi so sánh theo N.

## Chi phí MPI_Reduce và phạm vi đo

- N = 1,000,000. Ở p = 12 tối ưu theo tính toán, trung vị MPI_Reduce là 0.00004407 s (35.80% của trung vị tính toán). Tỷ lệ lớn nhất theo p quan sát được là 80.09% tại p = 16.
  - Khởi tạo và tính toán. Reduction p = 6, 0.00208271 s. MPI p = 16, 0.00080471 s.
  - Toàn bộ chương trình. Reduction p = 16, 0.01557640 s. MPI p = 2, 0.05355250 s.
- N = 10,000,000. Ở p = 12 tối ưu theo tính toán, trung vị MPI_Reduce là 0.00077870 s (15.15% của trung vị tính toán). Tỷ lệ lớn nhất theo p quan sát được là 46.60% tại p = 16.
  - Khởi tạo và tính toán. Reduction p = 16, 0.01816290 s. MPI p = 16, 0.01021980 s.
  - Toàn bộ chương trình. Reduction p = 8, 0.05657870 s. MPI p = 2, 0.09602710 s.
- N = 100,000,000. Ở p = 16 tối ưu theo tính toán, trung vị MPI_Reduce là 0.00651090 s (13.31% của trung vị tính toán). Tỷ lệ lớn nhất theo p quan sát được là 13.31% tại p = 16.
  - Khởi tạo và tính toán. Reduction p = 16, 0.20068900 s. MPI p = 16, 0.15304990 s.
  - Toàn bộ chương trình. Reduction p = 16, 0.52117020 s. MPI p = 4, 0.50926440 s.

Timer tính toán MPI chạy trên rank 0 và bao gồm tập hợp MPI_Reduce. Timer Reduce gồm cả thời gian rank 0 chờ các tiến trình khác. Tỷ lệ trong bảng là tỷ số của hai trung vị. Tổng khởi tạo và tính toán bằng một lần khởi tạo cộng thời gian tính toán trung bình trên mỗi lần lặp. Thời gian toàn chương trình bao gồm khởi động tiến trình, tất cả lần lặp, kiểm chứng và kết thúc. MPI kiểm chứng bằng cách sinh lại dữ liệu trên rank 0, còn các bản kia đọc hai vectơ đã cấp phát. So sánh toàn chương trình vì thế phản ánh cả hai cách kiểm chứng.

## Hiệu suất vượt 1 và giới hạn diễn giải

Mỗi dòng xét một mốc mà hiệu suất từ trung vị vượt 1. Số lượt vượt 1, khoảng Q1–Q3 và hai nửa đợt lấy từ tỷ lệ ghép theo vòng.
- Tuần tự + SIMD, N = 1,000,000, p = 1, mốc tuần tự. Hiệu suất 1.410479, vượt 1 trong 20/21 vòng, Q1–Q3 [1.155770, 1.538879], hai nửa đợt 1.392351 và 1.419171.
- MPI, N = 1,000,000, p = 1, mốc tuần tự. Hiệu suất 1.021103, vượt 1 trong 13/21 vòng, Q1–Q3 [0.944563, 1.107340], hai nửa đợt 1.015572 và 1.015366.
- Tuần tự + SIMD, N = 10,000,000, p = 1, mốc tuần tự. Hiệu suất 1.163476, vượt 1 trong 15/21 vòng, Q1–Q3 [0.981248, 1.237672], hai nửa đợt 1.174024 và 1.115613.
- Tuần tự + SIMD, N = 100,000,000, p = 1, mốc tuần tự. Hiệu suất 1.216669, vượt 1 trong 20/21 vòng, Q1–Q3 [1.178807, 1.273854], hai nửa đợt 1.227525 và 1.251364.
Mọi cấu hình p > 1 có hiệu suất từ trung vị không vượt 1 với cả hai mốc.

Ở p = 1, tỷ lệ so với tuần tự phản ánh khác biệt giữa các phiên bản.
Tỷ số IQR/trung vị tính toán lớn nhất là 66.04% ở MPI, N = 10,000,000, p = 16. Tỷ số cực đại/trung vị lớn nhất là 2.833 ở MPI, N = 1,000,000, p = 12.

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
python -B scripts/summarize_a1_final_unified.py results/a1_final_unified_20261226_194316_397518
```

Khi tái đo, dùng thư mục mới do runner in ra làm đối số cho lệnh tổng hợp. Các bài kiểm thử và kiểm tra bản xuất dùng lệnh được ghi tại `logs/verification.log`.
