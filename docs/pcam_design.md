# Thiết kế song song theo quy trình PCAM (`T07`)

Tài liệu trình bày thiết kế song song hóa theo 4 pha PCAM (*Partitioning, Communication, Agglomeration, Mapping*) cho hai bài toán của đồ án: Bài A2 (phân cụm K-means, nội dung thuyết trình chính ngày 21/12/2026) và Bài A1 (tích vô hướng 2 vector, bổ sung ở Giai đoạn 6 cho báo cáo tổng hợp). Đặc tả định dạng tệp `.bin`, tham số dòng lệnh và lược đồ kết quả nằm tại [`docs/interface_contract.md`](interface_contract.md).

## 1. Phương pháp luận PCAM và mô hình truy cập bộ nhớ

### 1.1. Quy trình 4 pha và mô hình chi phí thực thi

Quy trình PCAM tách bài toán song song qua bốn bước liên tiếp:
1. Partitioning: chia bài toán theo miền dữ liệu (*Domain Decomposition*) hoặc chức năng (*Functional Decomposition*) thành các tác vụ mịn để khai thác mức đồng thời tối đa (*Concurrency*).
2. Communication: xác định dữ liệu trao đổi giữa các tác vụ. Trên bộ nhớ chia sẻ (*OpenMP*), giao tiếp diễn ra qua đồng bộ khóa hoặc bộ đệm riêng; trên bộ nhớ phân tán (*MPI*), giao tiếp đi qua các hàm tập thể như `MPI_Scatterv`, `MPI_Bcast`, `MPI_Reduce`, và `MPI_Allreduce`.
3. Agglomeration: gom các tác vụ mịn thành khối thô hơn để tăng tính địa phương dữ liệu (*Locality*), tận dụng cache L1/L2/L3, vector hóa SIMD và giảm số lần đồng bộ.
4. Mapping: phân phối các khối việc lên luồng hoặc tiến trình sao cho cân bằng tải (*Load Balancing*), giảm thời gian chờ đồng bộ (`T_idle`) và tránh tranh chấp cache.

Thời gian thực thi song song trên $p$ đơn vị xử lý được mô hình hóa theo công thức:

$$T_p = \max_{0 \le r < p} \left( T_{\text{comp}}^{(r)} + T_{\text{comm}}^{(r)} + T_{\text{idle}}^{(r)} \right), \qquad T_{\text{comm}}^{(\text{msg})} = t_s + t_w L$$

Trong đó $t_s$ là độ trễ khởi tạo thông điệp hoặc đồng bộ, $t_w$ là nghịch đảo băng thông truyền, và $L$ là kích thước bản tin tính theo byte hoặc số phần tử. Mỗi phương án thiết kế được đánh giá qua 4 tiêu chí: Concurrency, Scalability, Locality và Modularity.

### 1.2. Phân loại truy cập bộ nhớ và False Sharing

Trên máy đa nhân bộ nhớ chia sẻ CC-UMA/SMP, truy cập vùng nhớ từ nhiều luồng rơi vào 3 nhóm. Các mảng chỉ đọc chung như ma trận dữ liệu `X` hay tâm cũ `c_old` thuộc nhóm CR (*Concurrent Read*), cho phép đọc song song không cần khóa và tận dụng tốt cache chia sẻ. Các biến ghi tách biệt theo chỉ số hoặc theo mã luồng như `labels[i]` và bộ đệm riêng `local_buf[tid]` thuộc nhóm ER/EW (*Exclusive Read / Exclusive Write*), không gây tranh chấp logic nhưng vẫn phát sinh False Sharing nếu hai luồng ghi vào hai ô nhớ khác nhau nằm chung một cache line 64 byte. Mọi vùng tổng dùng chung như bộ tích lũy tâm `sums[K * D]` hay bộ đếm `counts[K]` thuộc nhóm CW (*Concurrent Write*), bắt buộc phải có cơ chế đồng bộ (`critical`, `atomic`) hoặc nhân bản cục bộ theo từng luồng rồi gộp lại sau.

```text
Cache Line 64 byte = 8 phan tu double (8 x 8B):
+----------+----------+----------+----------+----------+----------+----------+----------+
|  sum[0]  |  sum[1]  |  sum[2]  |  sum[3]  |  sum[4]  |  sum[5]  |  sum[6]  |  sum[7]  |
| (Thread0)| (Thread1)| (Thread2)| (Thread3)| (Thread4)| (Thread5)| (Thread6)| (Thread7)|
+----^-----+----^-----+----------+----------+----------+----------+----------+----------+
     |          |  Hai luong ghi hai bien doc lap nhung chung cache line 64B
     +----------+--> Cache coherence invalidate lien tuc (False Sharing)

Khac phuc bang alignas(64): moi luong nam tren mot cache line 64B rieng biet.
```

## 2. Thiết kế PCAM tổng quát cho K-means song song

Phần này mô tả kiến trúc song song hóa tổng quát cho ma trận đầu vào bất kỳ $X \in \mathbb{R}^{N \times D}$ (lưu liên tiếp theo hàng kiểu `row-major`, `double`, 8 byte mỗi phần tử) với số cụm $K$ ($1 \le K \le N$) chạy trên $p$ đơn vị xử lý.

### 2.1. Pha 1: Partitioning và đồ thị phụ thuộc dữ liệu

Thuật toán Lloyd chạy qua chuỗi vòng lặp $t = 1 \dots T_{\max}$. Giữa hai vòng lặp liên tiếp tồn tại phụ thuộc mang vòng (*Loop-Carried Dependence*) vì tâm cụm $C^{(t)}$ vừa cập nhật quyết định phép gán nhãn ở vòng $t + 1$, nên việc song song hóa diễn ra bên trong từng vòng lặp.

Mỗi vòng Lloyd gồm ba phần tính toán phụ thuộc dữ liệu theo trình tự: gán nhãn cho từng điểm, cập nhật tâm cụm mới và tính tổng sai số bình phương `SSE`.

Ý tưởng song song hóa bước gán cụm dựa trên tính độc lập giữa các điểm dữ liệu. Ở đầu vòng lặp, mảng tâm cũ $C^{(t-1)}$ chỉ được đọc chung (*Concurrent Read*), nên khoảng cách từ điểm $i$ tới $K$ tâm không phụ thuộc vào điểm nào khác. Hàm `assign_clusters_omp` và lượt đầu của `run_kmeans_omp_fused_padded_simd` phân rã công việc theo trục $N$ điểm qua `#pragma omp parallel for ... schedule(runtime)` kết hợp `reduction(+ : changed_points)` để cộng dồn số điểm đổi nhãn mà không cần khóa. Bên trong mỗi điểm $i$, vòng lặp duyệt $c = 0 \dots K-1$ chạy tuần tự để giữ phép so sánh `<` ngặt (khi hòa luôn chọn chỉ số cụm nhỏ nhất):

$$\text{label}^{(t)}[i] = \arg\min_{0 \le k < K} \sum_{j=0}^{D-1} \left( X_{i,j} - C^{(t-1)}_{k,j} \right)^2$$

Ở mức vector, biến thể `omp_fused_padded_simd` chẻ tiếp vòng lặp tính bình phương khoảng cách theo chiều $D$ bằng `#pragma omp simd reduction(+ : dist)` để xử lý song song nhiều tọa độ trên các làn SIMD. Ba biến thể còn lại dùng chung `assign_clusters_omp` với hàm `point_sq_dist`.

Bước cập nhật tâm kết hợp hai trục phân rã $N$ và $K$ qua ba tiểu pha nối tiếp để tạo tâm mới $C^{(t)}$ và đánh giá tổng sai số $SSE^{(t)}$:

1. Tiểu pha 2a (cộng dồn `sums` và `counts` theo trục $N$): vì số điểm $N$ thường lớn hơn rất nhiều so với số cụm $K$, việc cộng vector $X_i$ vào xô cụm `cid = labels[i]` được chia theo chỉ số điểm $i \in [0, N)$ bằng `#pragma omp for schedule(runtime)`. Tranh chấp ghi đồng thời tại xô cụm dùng chung được xử lý bằng khóa (`critical`, `atomic`), bộ đệm riêng theo luồng (`omp_thread_local`), hoặc gộp ngay vào cuối bước gán nhãn trong cùng một vòng lặp duyệt `X` ở `omp_fused_padded_simd` (kèm `#pragma omp simd` theo $D$).
2. Tiểu pha 2b (gộp bộ đệm và chia tạo `c_new` theo trục $K$): sau khi mọi luồng cộng xong, mỗi cụm $k \in [0, K)$ độc lập với nhau khi tính trung bình cộng và giữ lại `c_old[k]` nếu `count[k] == 0`. Vì vậy `omp_thread_local` và `omp_fused_padded_simd` chuyển sang song song hóa theo trục $K$ cụm bằng `#pragma omp for schedule(static)` (`merge_single_cluster`), mỗi luồng gộp đủ $p$ bộ đệm cho phần cụm mình phụ trách. Hai biến thể `omp_critical` và `omp_atomic` cộng thẳng vào một mảng `sums`/`counts` chung nên sau khi kết thúc vùng `parallel for` chỉ gọi `detail::finalize_centroids_from_buffers` tuần tự trên `K` cụm.
3. Tiểu pha 2c (tính `curr_sse` theo trục $N$): khi tâm mới $C^{(t)}$ đã hoàn thiện, việc tính $SSE^{(t)} = \sum_{i=0}^{N-1} \|X_i - C^{(t)}_{\text{label}^{(t)}[i]}\|_2^2$ quay lại phân rã theo trục $N$ điểm với `#pragma omp for schedule(runtime) reduction(+ : curr_sse)` (cộng thêm `#pragma omp simd reduction(+ : dist)` theo chiều $D$ ở `omp_fused_padded_simd`).

```mermaid
flowchart TD
    ReadInputs["Doc X (CR, N*D) va C_old (CR, K*D)"] --> AssignPhase["Pha 1: Gan cum song song theo N (EW labels[i], reduction changed_points)"]
    AssignPhase --> Barrier1["Barrier 1 (Hoan tat toan bo labels[i] & changed_points)"]
    Barrier1 --> UpdateAccum["Pha 2a: Cong don sum[K*D], count[K] theo N (khoa hoac local_buf[tid])"]
    UpdateAccum --> CentroidDiv["Pha 2b: Chia tao C_new[K*D] (song song theo K voi local_buf, tuan tu voi critical/atomic)"]
    CentroidDiv --> Barrier2["Barrier 2 (Dam bao C_new hoan chinh truoc khi tinh SSE)"]
    Barrier2 --> EvalSSE["Pha 3: Tinh SSE song song theo N tren C_new[labels[i]] (CR / reduction)"]
    EvalSSE --> StopCheck{"Kiem tra dung: FixedIter hay Tol?"}
    StopCheck -- "Tiep tuc vong t+1" --> ReadInputs
    StopCheck -- "Hoi tu hoac dat max_iter" --> EndLoop["Ghi KMeansIterStat vao RAM -> Do Peak RSS -> Xuat SSE log"]
```

Rào chắn `Barrier 1` giữa Pha 1 và Pha 2a là bắt buộc với các biến thể quét 2 lượt vì mọi điểm $i \in [0, N)$ đều có thể rơi vào bất kỳ cụm $k \in [0, K)$ nào. Nếu một luồng bắt đầu chia `sum[k] / count[k]` khi luồng khác chưa cập nhật xong mọi điểm thuộc cụm `k`, giá trị `C_new[k]` sẽ sai.

Trong mã nguồn [src/kmeans/kmeans_omp.cpp](../src/kmeans/kmeans_omp.cpp), cấu trúc rào chắn thực tế chia làm hai nhóm. Ở `omp_thread_local` và `omp_fused_padded_simd`, tiểu pha gộp theo $K$ và tiểu pha tính `curr_sse` theo $N$ dùng chung một vùng `#pragma omp parallel` (ở `omp_thread_local` gồm cả tiểu pha 2a), tận dụng rào chắn ngầm của `#pragma omp for schedule(static)` để bảo đảm `c_new` hoàn thiện trước khi vào vòng tính `curr_sse`. Nhờ vậy mỗi vòng Lloyd chỉ mở `2` vùng `parallel` (với `omp_fused_padded_simd`, vùng đầu tiên gộp chung Pha 1 và Pha 2a nên lược bỏ rào chắn giữa hai bước này). Hai biến thể `omp_critical` và `omp_atomic` mở `3` vùng `parallel` tách rời (`Assign`, `UpdateAccum`, `EvalSSE`) và chạy `finalize_centroids_from_buffers` tuần tự ở giữa.

### 2.2. Pha 2: Communication và các chiến lược xử lý ghi đồng thời

Tranh chấp ghi đồng thời (CW) chỉ phát sinh tại bước cộng `X[i, :]` vào `sums[cid, :]` và tăng `counts[cid]`. Bảng dưới đây đối chiếu 4 phương án xử lý CW trên OpenMP cùng phương án phân tán MPI trên trục song song và chi phí đồng bộ:

| Biến thể | Mô hình giao tiếp | Cách xử lý CW & gộp tạo `c_new` | Số vùng `parallel` & chi phí đồng bộ mỗi vòng | Lưu lượng đọc `X` từ bộ nhớ mỗi vòng |
| :--- | :--- | :--- | :--- | :--- |
| `omp_critical` | OpenMP `critical` | Khóa toàn cục quanh bước cập nhật cụm theo $N$; sau đó `finalize_centroids_from_buffers` chia tuần tự | `3` vùng `parallel`; $O(N)$ lần tranh khóa toàn cục, mỗi lần giữ khóa $O(D)$ phép cộng (tuần tự hóa $O(N \cdot D)$) | $2 \times 8ND$ byte (`2-pass`), cộng lượt đánh giá SSE |
| `omp_atomic` | OpenMP `atomic` | Khóa nguyên tử mức phần tử `sums[k*D + j]` và `counts[k]` theo $N$; chia `c_new` tuần tự | `3` vùng `parallel`; $O(N \cdot D)$ thao tác nguyên tử trên các dòng cache chia sẻ | $2 \times 8ND$ byte (`2-pass`), cộng lượt đánh giá SSE |
| `omp_thread_local` | OpenMP bộ đệm riêng | Pha 2a cộng theo $N$ vào `local_sums[tid][K*D]`, `local_counts[tid][K]`; Pha 2b gộp song song theo $K$ cụm | `2` vùng `parallel`; không khóa trong pha cộng; gộp $O(p \cdot K \cdot D)$ theo $K$ cụm trước khi tính SSE | $2 \times 8ND$ byte (`2-pass`), cộng lượt đánh giá SSE |
| `omp_fused_padded_simd` | OpenMP bộ đệm riêng `alignas(64)` + SIMD | Gộp Pha 1 và Pha 2a vào bộ đệm căn lề 64B (kèm `#pragma omp simd` theo $D$); Pha 2b gộp song song theo $K$ cụm; Pha 2c tính SSE kèm `#pragma omp simd` | `2` vùng `parallel`; không khóa, không False Sharing; gộp $O(p \cdot K \cdot D)$ trước lượt SSE | $1 \times 8ND$ byte để gán và tích lũy (`fused`), cộng lượt đánh giá SSE |
| `kmeans_mpi` | Bộ nhớ phân tán MPI | Rank 0 gọi `MPI_Scatterv` chia đều $N/p$ điểm và `MPI_Bcast` tâm ban đầu; mỗi rank tự gán cụm, tự tích lũy rồi gọi `MPI_Allreduce` | Mỗi vòng truyền $8(KD + K + 2)$ byte (`sums`, `counts`, `changed_points`, `sse`) | $8(N/p)D$ byte mỗi rank ở mỗi lượt quét cục bộ |

### 2.3. Giao tiếp trong khởi tạo K-means++ (`init_kmeanspp`)

Thuật toán `K-means++` chọn tuần tự từng tâm $c = 1 \dots K - 1$ vì phân phối xác suất chọn tâm tiếp theo phụ thuộc vào tập tâm đã chọn trước đó. Tuy nhiên ở mỗi bước $c$, việc cập nhật khoảng cách bình phương nhỏ nhất `min_dist_sq[i]` tới tâm mới nhất `newest` trên cả $N$ điểm là hoàn toàn độc lập với chi phí $O(ND)$ mỗi bước (tổng $O(NKD)$).

Trong bản cài đặt thực tế ([`src/kmeans/kmeans_init.cpp`](../src/kmeans/kmeans_init.cpp)), khi `init_parallel = true` (`--init-omp 1`), `update_and_block_sums_omp` chia $N$ điểm thành `nblocks = std::min(threads, n)` khối liên tiếp theo công thức chia đều của MPI:
1. Toàn bộ luồng cập nhật song song `min_dist_sq[i]` qua `#pragma omp for schedule(runtime)` (truy cập EW trên từng phần tử `i`).
2. Sau vòng lặp, các luồng nhận từng khối rời rạc `b = tid; b < nblocks; b += team` để tính tổng từng khối `block_sum[b]` theo đúng thứ tự chỉ số. Cách tách này không dùng mệnh đề OpenMP `reduction(+:...)` nên giữ nguyên thứ tự cộng dấu phẩy động bên trong mỗi khối và phục vụ trực tiếp thuật toán lấy mẫu hai mức `pick_weighted` (tìm khối trước, quét bên trong khối sau).
3. Nếu tổng `block_sum` bằng `0` (mọi điểm chưa chọn đều trùng tâm đã có), bộ khởi tạo rút đều từ các chỉ số có `chosen[i] == 0`.

### 2.4. Pha 3 và 4: Agglomeration, Mapping và dự toán bộ nhớ

Trong pha Agglomeration, hai kỹ thuật quyết định hiệu năng là tăng kích thước hạt và căn lề phần cứng. Thay vì tạo $N$ tác vụ rời rạc, vòng lặp chia các đoạn điểm liên tiếp cho mỗi luồng và giữ bộ tích lũy `local_sums` cùng `local_counts` cấp phát qua `Aligned64Allocator` (làm tròn bước nhảy `sum_stride` và `count_stride` lên bội số 8 phần tử tương ứng bội số 64 byte để loại bỏ False Sharing). Biến thể `omp_fused_padded_simd` đồng thời vector hóa vòng lặp bên trong theo chiều $D$ bằng `#pragma omp simd`.

Ở pha Mapping, lựa chọn chiến lược lập lịch phụ thuộc vào đặc trưng phần cứng và phân bố dữ liệu:
- Lập lịch `static` phù hợp nhất khi mọi nhân CPU có tốc độ ngang nhau và chi phí xử lý mỗi điểm đồng đều, vì tận dụng tốt locality và không tốn chi phí điều phối vòng lặp.
- Lập lịch `dynamic(chunk)` hoặc `guided(chunk)` giúp cân bằng tải khi số lượng lõi không đồng nhất về xung nhịp (kiến trúc hybrid có P-core và E-core) hoặc khi độ đồng bộ bộ nhớ/nhánh lệch theo cụm, đánh đổi bằng chi phí lấy chunk từ hàng đợi runtime.
- Với nhánh MPI, phân hoạch theo lát liên tiếp `(N / p) * r + std::min(r, N % p)` qua `MPI_Scatterv` đảm bảo mỗi rank giữ số điểm chênh lệch tối đa `1` điểm, giữ cân bằng tải đồng đều trước mọi `MPI_Allreduce`.

Chi phí bộ nhớ (`Peak RSS`) tổng quát cho hệ thống có $p$ luồng OpenMP hoặc $p$ tiến trình MPI (cùng giữ hai bản sao tâm $C_{\text{old}}, C_{\text{new}}$) như sau:

| Thành phần bộ nhớ | Mô hình OpenMP (`thread_local` / `fused_padded_simd`) | Mô hình MPI ($p$ tiến trình độc lập) |
| :--- | :--- | :--- |
| Ma trận dữ liệu `X` | $8 \cdot N \cdot D$ byte (1 bản dùng chung) | Rank 0 giữ `8ND` khi nạp từ đĩa, cộng thêm $8ND$ phân tán trên $p$ tiến trình (`~2 * 8ND` lúc đỉnh) |
| Mảng nhãn `labels` | $8 \cdot N$ byte (`uint64_t`) | Tổng $8 \cdot N$ byte chia đều trên $p$ rank |
| Bộ đệm tích lũy và tâm | $\approx p \cdot (K \cdot D + K) \cdot 8$ byte (cộng đệm 64B) | $p \times (2KD + K) \cdot 8$ byte riêng mỗi tiến trình |
| Chi phí tiến trình OS | 1 tiến trình đơn lẻ | $p$ không gian tiến trình và bộ đệm MS-MPI / OpenMPI |

### 2.5. Các quyết định thiết kế tổng quát quan trọng

Vòng `for (iter = 1..max_iter)` ngoài cùng chạy tuần tự vì hai lý do: các vòng lặp Lloyd phụ thuộc kết quả tâm vòng trước (*Loop-Carried Dependence*), và chuẩn OpenMP cấm thoát sớm bằng `break` từ bên trong một vòng lặp song song `#pragma omp for` khi chạy chế độ dừng theo ngưỡng sai số `tol`.

Trong pha cộng dồn tâm cụm, bài toán dùng bộ đệm riêng theo luồng thay cho OpenMP `reduction` vì mảng tâm có kích thước động $K \cdot D$ tại thời điểm chạy (OpenMP không hỗ trợ `reduction` trực tiếp trên `std::vector<double>`, còn dùng array section khó ép căn lề `alignas(64)` ổn định giữa các luồng).

Khi số luồng $p$ vượt quá số lõi vật lý, tính đúng đắn thuật toán không đổi nhưng hiệu năng tiến tới bão hòa do các luồng SMT dùng chung đơn vị tính toán (ALU) và tranh cache L1/L2. Khi dung lượng `8 * N * D` vượt quá kích thước cache L3 của bộ xử lý, bài toán chuyển từ trạng thái bị giới hạn bởi tính toán (*compute-bound*) sang giới hạn bởi băng thông DRAM (*memory-bound*); khi vượt RAM vật lý, tiến trình sẽ tráo trang chậm hoặc ném `std::bad_alloc` (CLI trả mã thoát `1`).

## 3. Áp dụng thiết kế vào bộ dữ liệu và máy chuẩn A2

Khi áp dụng kiến trúc tổng quát ở Mục 2 lên bộ dữ liệu *SUSY* (tối đa $N = 5{,}000{,}000, D = 18$, dung lượng `720 MB`) và các tập tổng hợp `synthetic_uniform` / `synthetic_skewed` ($D \in \{8, 18, 32, 64\}$) trên máy chuẩn A2 (`13th Gen Intel(R) Core(TM) i5-13420H`, `8` lõi vật lý / `12` luồng logic gồm `4 P-core + 4 E-core`, `L2 = 7 MB`, `L3 = 12 MB`, RAM `15.73 GB`), các tính chất lý thuyết ánh xạ trực tiếp sang bộ thí nghiệm OFAT (`E05` đến `E18`) như sau:

1. Ngưỡng tràn L3 cache và lợi thế `1-pass` (`E09` đến `E12`, `E16`):
   - Ở `N = 100k, D = 18` (`E09`), mảng `X` chiếm `14.4 MB`, bắt đầu chạm và vượt nhẹ `12 MB` L3 cache của `i5-13420H`.
   - Từ `N = 1M, D = 18` (`144 MB`, `E10`) lên toàn bộ tập SUSY `N = 5M, D = 18` (`720 MB`, `E05` và `E11`), dữ liệu tràn hoàn toàn khỏi L3 cache. Giảm một lượt quét DRAM bằng `omp_fused_padded_simd` ở đây đem lại mức tăng tốc rõ rệt: trên `E05` (`5M x 18`), `seq` mất `22,354.8 ms`, `omp_thread_local` (`p=12`) mất `4,167.6 ms` (`5.36x`), còn `omp_fused_padded_simd` (`p=12`) rút xuống `3,357.1 ms` (`6.66x` so với `seq` và `4.27x` so với `seq_simd`), khớp sát với `E11` (`seq` `21,901.1 ms`, `omp_fused_padded_simd` `3,242.8 ms`, `6.75x`). Tỷ lệ tăng thời gian tuần tự từ `E09` (`436.9 ms`) lên `E10` (`4,363.3 ms`) và `E11` (`21,901.1 ms`) lần lượt là `9.99x` và `5.02x`, sát lý thuyết tuyến tính `O(N)`. Với tập tổng hợp `E16` (`N = 1M, D = 64`), riêng `X` chiếm `512 MB` (`Peak RSS ~502 MiB`), giữ bài toán ở trạng thái thuần *memory-bound* (`seq` `13,703.5 ms` xuống `1,668.1 ms`, `8.22x`).
2. Tác động của kiến trúc hybrid `4 P-core + 4 E-core` và lập lịch (`E05`, `E08`):
   - Khi tăng `p` từ `8` lên `12` ở `E05` (`5M x 18`), 4 E-core và SMT giúp rút thời gian trung vị của `omp_fused_padded_simd` từ `3,707.8 ms` (`p=8`) xuống `3,357.1 ms` (`p=12`, nhanh hơn `9.46%`).
   - Do P-core nhanh hơn E-core và tập `skewed` (`E08`, `1M x 18`) tạo độ lệch kích thước cụm lớn, lịch `dynamic(1024)` đạt thời gian thấp hơn `static` trên cả `uniform` (`686.2 ms` vs `768.5 ms`, tăng tốc `6.34x` vs `5.66x`) lẫn `skewed` (`679.3 ms` vs `774.1 ms`, tăng tốc `6.16x` vs `5.41x`). Trên Windows 11, harness benchmark sử dụng cờ `--win-high-priority` (`HIGH_PRIORITY_CLASS`) và kiểm tra `% Processor Performance` trước từng thí nghiệm trong `Legion Performance Mode` để giữ cùng một trạng thái xung nhịp Turbo xuyên suốt các phép đo.
3. Tranh chấp đồng bộ và dấu chân RAM `O(pKD)` (`E06`, `E07`, `E13`):
   - Ở `N = 100k` (`E06`) và `N = 1M` (`E07`, `D = 18`), `omp_critical` (`t_update = 1,494.2 ms` ở `E07`) và `omp_atomic` (`t_update = 1,295.9 ms`) chậm hơn hẳn `omp_thread_local` (`119.8 ms`) và `omp_fused_padded_simd` (`61.7 ms`, đạt `5.76x` tổng thể) do nghẽn khóa và cache-line ping-pong trong pha Update.
   - Ở `E13` (`N = 1M, D = 18, p = 12`), dung lượng `X + labels` giữ ổn định quanh `144.9 MiB`, trong khi bộ đệm `ThreadLocalScratch` (`O(pKD)`) chỉ tăng từ `14.6 KiB` (`K = 8`) lên `58.5 KiB` (`K = 32`) và `234.0 KiB` (`K = 128`), nên `Peak RSS` thực đo chỉ nhích nhẹ từ `150.9` lên `151.1 MiB`, còn speedup của `omp_fused_padded_simd` giữ ổn định trong khoảng `5.93x` đến `6.80x`. Ở `E11` (`5M x 18`), `Peak RSS` thực đo đạt `730.8 MiB`.
4. Lưu lượng truyền thông `kmeans_mpi` (`E18`):
   - Tại cấu hình `N = 1M, D = 18`, thông điệp `MPI_Allreduce` mỗi vòng tăng từ `(32 * 18 + 32 + 2) * 8 = 4,880 byte` (~`4.88 KB`) tại `K = 32` lên `(128 * 18 + 128 + 2) * 8 = 19,472 byte` (~`19.47 KB`) tại `K = 128`, giúp tách rõ phần chi phí truyền thông `t_comm_ms` và phần RAM tiến trình nhân lên theo $p$ khi đối chiếu trực tiếp với OpenMP.

## 4. Thiết kế PCAM cho Bài A1 (Tích vô hướng 2 vector, Giai đoạn 6)

Phần thiết kế PCAM chi tiết cho Bài A1 sẽ được bổ sung đồng bộ cùng cụm `T09..T14` và `T38` ở Giai đoạn 6 để hoàn thiện báo cáo tổng hợp.
