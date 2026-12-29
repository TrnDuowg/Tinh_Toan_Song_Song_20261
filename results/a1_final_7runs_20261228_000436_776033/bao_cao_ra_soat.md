# Rà soát phương pháp đo và thực nghiệm chính thức A1

Đợt đo trên branch `quynhanh`, Intel Core i7-13620H, Windows 11, GCC UCRT64 16.2.0, MS-MPI 10.1.12498.52. Chương trình chạy trên nguồn AC với power plan Balanced. Có 102 cấu hình, 102 warmup và 714 lượt đo chính thức. Pilot đủ ma trận gồm 102 lượt. Năm lượt kiểm chứng timer có ghi thời gian từng rank được chạy riêng bằng bản instrumented trước pilot đủ ma trận.

Mỗi vòng xáo trộn đủ 102 cấu hình bằng seed 20261226. Pilot đủ ma trận dùng seed 20261227. Mỗi warmup là một lần gọi CLI riêng, theo cùng phương thức của đợt trước. Trong mỗi lần gọi, `reps=10` tại \(N=10^6\) và `reps=1` tại \(N=10^7,10^8\). Toàn bộ 714 lượt hợp lệ được giữ. Giá trị sai số tương đối lớn nhất trong đợt chính thức, kể cả warmup, là \(1.4574\times10^{-15}\). Kahan trên `long double` 64 bit phần định trị khớp tham chiếu hữu tỉ độc lập sau khi làm tròn về `double`.

## Timer MPI

Timer cũ lấy đoạn từ lúc rank 0 đi qua barrier đầu pha tính đến sau lần Reduce cuối. Phép Reduce trả kết quả về root có thể hoàn tất ở root trong khi rank khác vẫn ở trong lời gọi tập thể. Timer khởi tạo cũ bắt đầu sau barrier đầu và kết thúc sau barrier thứ hai, nên lẫn thời gian chờ hoặc rời barrier của rank 0.

- `t_init_ms` lấy max của thời gian cấp phát và điền dữ liệu cục bộ. Kiểm tra cấp phát và barrier nằm ngoài khoảng đo.
- `t_compute_ms` lấy khoảng thời gian dài nhất giữa các rank của toàn bộ vòng lặp tính cục bộ và Reduce cộng kết quả, rồi chia cho `reps`. Phép Reduce với `MPI_MAX` tổng hợp thời gian hai pha sau khi các timer dừng. Timer khởi tạo và timer tính có thể đạt cực đại ở hai rank khác nhau.
- `t_comm_ms` là thời gian trung bình rank 0 ở trong Reduce cộng kết quả, gồm cả thời gian chờ nếu có. Khoản này đã nằm trong `t_compute_ms`. `t_total_ms` bằng `t_init_ms + t_compute_ms`.

Bản đối chứng gom các khoảng đo từng rank bằng Gather ngoài vùng đo. Trong cả năm ca, giá trị chương trình xuất khớp max quan sát độc lập, với thời gian tính quy về một rep. Hai ca chèn 80 ms vào rank 1 trước mỗi mốc dừng để kiểm tra tình huống rank 0 kết thúc sớm.

| N | p | Chèn trễ | Init rank 0 / max (ms) | Compute rank 0 / max (ms/rep) |
|---:|---:|---|---:|---:|
| 1.000.000 | 1 | Không | 3,392 / 3,392 | 0,645 / 0,645 |
| 1.000.000 | 2 | Rank 1 | 1,591 / 85,862 | 0,323 / 8,470 |
| 10.000.000 | 16 | Không | 4,130 / 9,381 | 5,504 / 5,872 |
| 10.000.000 | 4 | Rank 1 | 13,882 / 94,468 | 5,047 / 87,823 |
| 100.000.000 | 16 | Không | 48,093 / 120,875 | 55,327 / 55,327 |

Xem [mã bản đối chứng](logs/mpi_timer_probe.cpp) và [thời gian từng rank](logs/timer-probe.jsonl).

## OpenMP Reduction và vector hóa

Kernel mới lập lịch theo chỉ số khối. Mỗi khối đầy đủ có 4096 phần tử, khối cuối kết thúc tại \(N\), và mỗi phần tử thuộc đúng một khối. Luồng cộng dồn bù Kahan trên tổng các khối nhận được, sau đó dùng OpenMP Reduction để hợp nhất tổng các luồng. MPI vẫn chia dải cân bằng theo rank và cộng bù Kahan các khối trong dải cục bộ. Với kernel OpenMP Reduction, lựa chọn `--chunk` được tính theo khối. Pha khởi tạo, False Sharing và Padding vẫn lập lịch theo phần tử. Hai kernel dùng ô nhớ `volatile` để khảo sát False Sharing và Padding giữ nguyên.

Báo cáo GCC `-fopt-info-vec-all` dùng cùng cờ tối ưu của benchmark, gồm `-O3 -march=native`.

| Vòng lặp | Trước | Sau |
|---|---|---|
| OpenMP Reduction | Dòng 85, `unsupported control flow in loop` tại nhánh đếm phần tử | Dòng 89, vector 32 byte, unroll 4, phần đuôi vector 16 byte |
| MPI `local_dot` | Dòng 36, vector 32 byte, unroll 4, phần đuôi vector 16 byte | Cùng kết quả tại dòng 36 |

Bốn báo cáo ở [logs](logs/). Các cờ build không có `-ffast-math`. Kết quả `test_dot` ở release và debug bao gồm các kích thước 0, 4095, 4096, 4097, trường hợp nhiều luồng hơn phần tử, schedule/chunk và nhiều reps. Hai chương trình test MPI đều đạt ở 1, 2 và 4 rank. Xem [log unit test và MPI](logs/tests.log) và [log regression và bản xuất](logs/verification.log).

## Kết quả theo kích thước

Mỗi ô ghi **trung vị tính toán (ms) / p** tại cấu hình tốt nhất theo tiêu chí này trong từng phiên bản.

| N | Tuần tự | Tuần tự + SIMD | False Sharing | Padding | OpenMP Reduction | MPI |
|---:|---:|---:|---:|---:|---:|---:|
| 1.000.000 | 0,552 / 1 | 0,416 / 1 | 0,554 / 16 | 0,443 / 16 | 0,263 / 16 | 0,157 / 10 |
| 10.000.000 | 7,530 / 1 | 6,262 / 1 | 5,815 / 16 | 5,467 / 12 | 5,449 / 6 | 5,133 / 10 |
| 100.000.000 | 81,989 / 1 | 61,956 / 1 | 54,774 / 16 | 52,920 / 12 | 49,163 / 12 | 48,041 / 8 |

| N | OpenMP Reduction, speedup / hiệu suất theo \(T_{seq}\) | MPI, speedup / hiệu suất theo \(T_{seq}\) | OpenMP Reduction, speedup / hiệu suất theo \(T_1\) | MPI, speedup / hiệu suất theo \(T_1\) |
|---:|---:|---:|---:|---:|
| 1.000.000 | 2,100× / 13,13% | 3,515× / 35,15% | 2,152× / 13,45% | 3,952× / 39,52% |
| 10.000.000 | 1,382× / 23,03% | 1,467× / 14,67% | 1,374× / 22,90% | 1,542× / 15,42% |
| 100.000.000 | 1,668× / 13,90% | 1,707× / 21,33% | 1,494× / 12,45% | 1,560× / 19,50% |

Ở cấu hình MPI nhanh nhất theo tính toán cho ba kích thước, trung vị của Reduce rank 0 lần lượt là 0,0364, 0,5847 và 1,6183 ms. Riêng tại \(N=10^8\), MPI nhanh nhất theo tổng init và compute ở \(p=12\) với 166,814 ms. Nếu tính toàn bộ lần gọi, cấu hình Reduction nhanh nhất là 492,296 ms và cấu hình MPI nhanh nhất là 501,319 ms. Wall time gồm thời gian khởi chạy, kiểm chứng và kết thúc tiến trình, nên phản ánh cả chi phí vận hành và phương thức đọc hoặc tái sinh đầu vào cho kiểm chứng.

## Đối chiếu với đợt 21 lượt và các giá trị bất thường

Hai đợt được kiểm tra độc lập và đối chiếu theo cùng \((N,\text{phiên bản},p)\) trong [previous_comparison.csv](previous_comparison.csv). Bảng dưới so cấu hình tốt nhất của từng đợt, có thể khác \(p\).

| N | Reduction 21 lượt → 7 lượt (ms, p) | MPI 21 lượt → 7 lượt (ms, p) |
|---:|---:|---:|
| 1.000.000 | 0,281 / 16 → 0,263 / 16 | 0,123 / 12 → 0,157 / 10 |
| 10.000.000 | 5,384 / 4 → 5,449 / 6 | 5,140 / 12 → 5,133 / 10 |
| 100.000.000 | 49,861 / 16 → 49,163 / 12 | 48,920 / 16 → 48,041 / 8 |

- Tại \(N=10^7,p=16\), lượt 4 đợt 21 có 0,7153 ms tính toán và 0,0202 ms trong Reduce rank 0, tương đương 223,68 GB/s hiệu dụng. Đợt mới cùng cấu hình có 5,5502–8,0356 ms, trung vị 6,1400 ms so với 5,8475 ms trước đây. Mức cao nhất của mọi lượt MPI tại kích thước này trong đợt mới là 33,65 GB/s. Pilot xác nhận thiếu sót của timer rank 0 có thể làm mất thời gian đuôi của rank khác. Lượt cũ không có dữ liệu từng rank để quy toàn bộ chênh lệch cho thiếu sót đó.
- Cấu hình MPI \(N=10^6,p=16\) vẫn có một lượt đạt 270,18 GB/s, tương ứng 0,05922 ms/rep. Hai mảng cộng lại chỉ 16 MB, khoảng 1 MB/rank và được đọc 10 lần trong cùng tiến trình. Chỉ số \(16N/t_{compute}\) đo lượng dữ liệu thuật toán xử lý trên thời gian, nên tái sử dụng cache là một khả năng. Bộ đếm phần cứng và affinity từng rank không được ghi theo lượt.
- Quy tắc 1,5 IQR trong từng cấu hình đánh dấu 37 lượt chậm và 2 lượt nhanh trong [compute_outliers.csv](compute_outliers.csv). Hai lượt nhanh thuộc Reduction \(N=10^6,p=1\) và Padding \(N=10^8,p=16\). Lượt lệch cao nhất theo hệ số là tuần tự \(N=10^6\), 1,594 ms so với trung vị 0,552 ms. Các lượt này qua đối chiếu thời gian wall, công thức thời gian và sai số. Biến động xuất hiện cả ở bản tuần tự, ngoài phạm vi thay đổi timer MPI. Dữ liệu hiện có chưa xác định được tác động riêng của bộ lập lịch, tần số hay cache. Mọi hiệu suất vượt 1 trong bảng tổng hợp đều ở \(p=1\) theo mốc tuần tự có cờ biên dịch riêng.
- Tuần tự tại \(N=10^8\) cũng tăng 12,49% về thời gian so với đợt 21. Các thay đổi về miền đo MPI, vector hóa OpenMP và biến động giữa hai đợt cùng xuất hiện trong bảng so sánh.

## Tệp và trạng thái bàn giao

[Báo cáo tổng hợp](README.md), [số liệu CSV](summary.csv), [số liệu JSON](summary.json), [bảng LaTeX](tables.tex), [biểu đồ PDF và PNG](figures/), [dữ liệu thô](raw.csv), [log từng lượt](attempts.jsonl), [lịch đo](matrix.json), [môi trường](metadata.json) và [kiểm tra toàn vẹn](quality.json). CSV và JSON tổng hợp chứa median, min, max, Q1, Q3, IQR, độ lệch chuẩn mẫu, thời gian từng pha, băng thông cùng speedup và efficiency theo cả hai mốc.

```text
## quynhanh...origin/quynhanh
 M docs/interface_contract.md
 M scripts/run_a1_final_unified.py
 M scripts/summarize_a1_final_unified.py
 M src/dot/dot_mpi.cpp
 M src/dot/dot_omp.cpp
?? TTSS_20261_KMeans_Slide/
?? results/a1_final_7runs_20261228_000436_776033/
?? results/a1_t13_t38_dry_20261221_154326/

 docs/interface_contract.md            |  7 +--
 scripts/run_a1_final_unified.py       | 26 +++++++---
 scripts/summarize_a1_final_unified.py | 97 ++++++++++++++++++++++++-----------
 src/dot/dot_mpi.cpp                   | 14 ++++--
 src/dot/dot_omp.cpp                   | 21 ++++----
 5 files changed, 109 insertions(+), 56 deletions(-)
```

Chưa commit, chưa push. Chờ Anti review độc lập.
