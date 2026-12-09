# Thiết kế song song theo quy trình PCAM (`T07`)

Tài liệu này trình bày thiết kế song song theo quy trình 4 pha **PCAM** (*Partitioning – Communication – Agglomeration – Mapping*) cho **Bài A2 — Chủ đề 6 (K-means song song, trọng tâm thuyết trình `21/12/2026`)** và **Bài A1 (Tích vô hướng 2 vector, phần Báo cáo)**, dùng chung hợp đồng giao diện tại [`docs/interface_contract.md`](interface_contract.md).

---

## 1. Phương pháp luận PCAM & Mô hình truy cập bộ nhớ

### 1.1. Quy trình 4 pha PCAM và Mô hình chi phí thực thi
1. **Partitioning (Phân chia):** Tách bài toán thành các tác vụ mịn theo miền dữ liệu (*Domain Decomposition*) hoặc chức năng (*Functional Decomposition*) để khai thác tối đa tính đồng thời (*Concurrency*).
2. **Communication (Giao tiếp):** Xác định luồng dữ liệu trao đổi giữa các tác vụ — trong bộ nhớ chia sẻ (*OpenMP*) là đồng bộ/ghi chung vùng nhớ, còn trong bộ nhớ phân tán (*MPI*) là thông điệp điểm-điểm hoặc tập thể (`MPI_Reduce`, `MPI_Bcast`, `MPI_Allreduce`).
3. **Agglomeration (Tích tụ):** Gom các tác vụ mịn thành hạt thô hơn để tăng tính địa phương dữ liệu (*Locality*), tận dụng cache L1/L2/L3 và vector hóa SIMD, đồng thời giảm chi phí đồng bộ/giao tiếp.
4. **Mapping (Ánh xạ):** Gán các tác vụ đã tích tụ lên luồng (`OpenMP`) hoặc tiến trình (`MPI`) sao cho cân bằng tải (*Load Balancing*), giảm `T_idle` và hạn chế tranh chấp tài nguyên phần cứng.

Mô hình thời gian thực thi song song trên $p$ đơn vị xử lý:

$$T_p = \max_{0 \le r < p} \left( T_{\text{comp}}^{(r)} + T_{\text{comm}}^{(r)} + T_{\text{idle}}^{(r)} \right), \qquad T_{\text{comm}}^{(\text{msg})} = t_s + t_w L$$

Trong đó $t_s$ là độ trễ khởi tạo thông điệp/đồng bộ, $t_w$ là nghịch đảo băng thông truyền thông, và $L$ là kích thước bản tin tính theo byte hoặc số phần tử. Bốn tiêu chí đánh giá thiết kế gồm: **Concurrency**, **Scalability**, **Locality**, và **Modularity**.

### 1.2. Phân loại truy cập bộ nhớ & False Sharing (64-byte Cache Line)
Trên hệ thống đa nhân bộ nhớ chia sẻ **CC-UMA / SMP** (cả Máy A1 `i7-13620H` lẫn Máy A2 `i5-13420H`), các tác vụ truy cập bộ nhớ theo 4 dạng:
- **CR (*Concurrent Read*):** Nhiều luồng đọc đồng thời mảng dữ liệu bất biến (`X`, `c_old`, `a`, `b`) $\rightarrow$ an toàn hoàn toàn, tận dụng tốt cache chia sẻ.
- **ER (*Exclusive Read*) / EW (*Exclusive Write*):** Mỗi luồng chỉ đọc/ghi vùng riêng (`labels[i]` theo lát chỉ số rời rạc hoặc bộ đệm riêng `local_buf[tid]`) $\rightarrow$ không cần khóa, **nhưng vẫn có nguy cơ False Sharing nếu các ô của hai luồng nằm chung một cache line `64 byte`**.
- **CW (*Concurrent Write*):** Nhiều luồng ghi đồng thời vào cùng một ô nhớ (biến tổng vô hướng, mảng tâm `centroids[K * D]`, bộ đếm `counts[K]`) $\rightarrow$ bắt buộc xử lý bằng đồng bộ hóa (`critical`/`atomic`) hoặc khử tranh chấp bằng nhân bản riêng (`reduction`, `thread_local`, `alignas(64)`).

```text
Cache Line 64 byte = 8 phần tử double (8 x 8B):
┌──────────┬──────────┬──────────┬──────────┬──────────┬──────────┬──────────┬──────────┐
│  sum[0]  │  sum[1]  │  sum[2]  │  sum[3]  │  sum[4]  │  sum[5]  │  sum[6]  │  sum[7]  │
│ (Thread0)│ (Thread1)│ (Thread2)│ (Thread3)│ (Thread4)│ (Thread5)│ (Thread6)│ (Thread7)│
└────▲─────┴────▲─────┴──────────┴──────────┴──────────┴──────────┴──────────┴──────────┘
     │          │  Hai luồng ghi hai biến độc lập nhưng chung cache line 64B
     └──────────┴──► Cache coherence invalidate liên tục (False Sharing)

Khắc phục bằng alignas(64): mỗi luồng nằm trên một cache line 64B riêng biệt -> 0 ping-pong.
```

---

## 2. Thiết kế PCAM cho Bài A2 — Chủ đề 6 (K-means song song, trọng tâm)

Xét tập dữ liệu $X \in \mathbb{R}^{N \times D}$ lưu liên tiếp theo hàng (*row-major*, `double`, `8` byte/phần tử) và $K$ tâm cụm $C^{(t)} \in \mathbb{R}^{K \times D}$. Với cấu hình neo $N = 10^6, D = 12$: kích thước mảng $X$ là $8 \cdot 10^6 \cdot 12 = 96\text{ MB}$; ở toàn bộ tập *Electric Motor Temperature* $N = 1{,}330{,}816, D = 12$ là $\approx 127.8\text{ MB}$ — đều vượt xa L3 cache, buộc thuật toán phải tối ưu băng thông DRAM.

### 2.1. Pha 1 — Partitioning & Đồ thị phụ thuộc dữ liệu (DAG)
Thuật toán Lloyd lặp $t = 1 \dots T_{\max}$ không thể song song hóa qua các vòng lặp liên tiếp do tồn tại **phụ thuộc mang vòng (*Loop-Carried Dependence*)**: tâm mới $C^{(t)}$ quyết định nhãn gán của vòng $t + 1$. Do đó việc phân rã tập trung vào **bên trong mỗi vòng lặp**:

- **Miền điểm dữ liệu ($N$ điểm):** Chia thành $N$ tác vụ gán cụm mịn $T_{\text{assign}}(i)$ với $0 \le i < N$. Mỗi tác vụ tính bình phương khoảng cách Euclid tới $K$ tâm (không lấy `sqrt`, hòa chọn chỉ số $k$ nhỏ nhất):

  $$\text{label}^{(t)}[i] = \arg\min_{0 \le k < K} \sum_{j=0}^{D-1} \left( X_{i,j} - C^{(t-1)}_{k,j} \right)^2$$

- **Miền tâm cụm ($K$ cụm $\times D$ chiều):** Tác vụ cập nhật $T_{\text{update}}(k)$ tổng hợp mọi điểm thuộc cụm $k$ để sinh $C^{(t)}_k$ (nếu `count[k] == 0`, giữ nguyên $C^{(t)}_k = C^{(t-1)}_k$), rồi đánh giá $SSE^{(t)} = \sum_{i=0}^{N-1} \|X_i - C^{(t)}_{\text{label}[i]}\|_2^2$ trên tâm mới $C^{(t)}$.

#### Đồ thị phụ thuộc trong một vòng lặp Lloyd (`Assignment -> Barrier -> Update -> SSE -> Check`)

```mermaid
flowchart TD
    ReadInputs["Đọc X (CR, N*D) và C_old (CR, K*D)"] --> AssignPhase["Pha 1: Gán cụm song song i = 0..N-1 (EW trên labels[i])"]
    AssignPhase --> Barrier1["Barrier 1 (Điểm đồng bộ bắt buộc: hoàn tất toàn bộ labels[i] & changed_points)"]
    Barrier1 --> UpdateAccum["Pha 2a: Cộng dồn sum[K*D], count[K] (Xử lý CW hoặc gộp bộ đệm riêng)"]
    UpdateAccum --> CentroidDiv["Pha 2b: Chia tạo C_new[K*D] (giữ C_old nếu count[k] == 0)"]
    CentroidDiv --> Barrier2["Barrier 2 (Đảm bảo C_new hoàn chỉnh trước khi đánh giá SSE)"]
    Barrier2 --> EvalSSE["Pha 3: Tính SSE trên C_new[labels[i]] (CR/Reduction)"]
    EvalSSE --> StopCheck{"Kiểm tra dừng: FixedIter hay Tol?"}
    StopCheck -- "Tiếp tục vòng t+1" --> ReadInputs
    StopCheck -- "Hội tụ hoặc đạt max_iter" --> EndLoop["Ghi KMeansIterStat vào RAM -> Đo Peak RSS -> Xuất SSE log"]
```

**Tại sao không thể bỏ `Barrier 1` giữa pha Assignment và pha Update?**
Vì mọi điểm $i \in [0, N)$ đều có thể thuộc bất kỳ cụm $k \in [0, K)$ nào: nếu một luồng chia `sum[k] / count[k]` để ghi `C_new[k]` khi luồng khác chưa gán/cộng xong toàn bộ điểm thuộc cụm $k$, giá trị tâm mới sẽ sai (*data race* đọc-ghi chưa đồng bộ).

*(Lưu ý cho bản 1-pass `omp_fused_padded_simd`: Pha `AssignPhase` và phần cộng dồn cục bộ vào bộ đệm riêng `alignas(64)` của từng luồng được gộp trong **1 lần duyệt `X`**, nên chỉ cần 1 rào chắn ở cuối pha duyệt trước khi gộp các bộ đệm luồng để sinh `C_new` và tính `SSE` trên `C_new`.)*

### 2.2. Pha 2 — Communication & 4 chiến lược xử lý ghi đồng thời (CW) + Nhánh MPI

| Biến thể | Dạng đồng bộ / Giao tiếp | Xử lý CW vào `sum[K*D]`, `count[K]` | Độ phức tạp giao tiếp / đồng bộ | Lưu lượng đọc `X` mỗi vòng |
| :--- | :--- | :--- | :--- | :--- |
| `omp_critical` | OpenMP `critical` | Khóa toàn cục quanh cập nhật cụm $\rightarrow$ tuần tự hóa hoàn toàn pha Update | $O(N)$ lần tranh khóa toàn cục, mỗi lần giữ khóa $O(D)$ phép cộng (tổng chi phí tuần tự hóa $O(N \cdot D)$, `E07` rất dễ chạm trần `120s`) | $2 \times 8ND$ byte (2-pass) |
| `omp_atomic` | OpenMP `atomic` | Tách khóa ở mức từng phần tử `sum[k*D + j]` và `count[k]` | $O(N \cdot D)$ thao tác nguyên tử trên cache line chia sẻ (lệch cụm ở `E08` gây nghẽn nặng) | $2 \times 8ND$ byte (2-pass) |
| `omp_thread_local` | OpenMP Private Buffer + Reduction | Mỗi luồng cộng vào `local_sums[t][K*D]`, `local_counts[t][K]` ở Pha 2, sau đó gộp song song theo cụm $k$ | $O(p \cdot K \cdot D)$ ở bước gộp cuối vòng | $2 \times 8ND$ byte (2-pass) |
| `omp_fused_padded_simd` | OpenMP Private `alignas(64)` Buffer + SIMD | Gộp Pha 1 + tích lũy cục bộ vào bộ đệm căn lề 64B ngay trong 1 lần duyệt DRAM, kết hợp `#pragma omp simd` theo $D$ | $O(p \cdot K \cdot D)$ cuối vòng; triệt tiêu False Sharing | **$1 \times 8ND$ byte (1-pass)** |
| `kmeans_mpi` | Bộ nhớ phân tán (`MPI`) | Rank $0$ dùng `MPI_Scatterv` phát $N/p$ điểm và `MPI_Bcast` $K \cdot D$ tâm; mỗi rank tự tích lũy cục bộ rồi gọi `MPI_Allreduce` | Mỗi vòng truyền $8(KD + K + 2)$ byte (`sums`, `counts`, `changed`, `sse`) đo vào `t_comm_ms` | $1 \times 8(N/p)D$ byte mỗi rank |

**Phân tích chi phí truyền thông `kmeans_mpi` (`E18`):**
Ở cấu hình neo $N = 10^6, D = 12$:
- Khi $K = 32$: lượng dữ liệu cộng gộp qua `MPI_Allreduce` mỗi vòng khoảng $(32 \times 12 + 32 + 2) \times 8 \approx 3.34\text{ KB}$ (nhỏ, độ trễ $t_s$ là chính).
- Khi tăng lên $K = 128$: bản tin tăng gấp $4\times$ lên $(128 \times 12 + 128 + 2) \times 8 \approx 13.3\text{ KB}$, làm nổi bật mức tăng của `t_comm_ms` (*`t_comm_allreduce`*) khi tăng $p$ trên cùng máy chuẩn (`E18`).

### 2.3. Thiết kế PCAM cho khởi tạo `K-means++` (`init_kmeanspp`)
- **Partitioning & Phụ thuộc:** Chọn $K$ tâm phải tuần tự qua $t = 1 \dots K - 1$ vì phân phối xác suất chọn tâm $t$ phụ thuộc vào tập $t$ tâm trước đó. Tuy nhiên, ở mỗi bước $t$, tính khoảng cách tối thiểu `min_dist_sq[i]` tới tâm mới nhất $C^{(t-1)}$ cho cả $N$ điểm là hoàn toàn độc lập (**$O(ND)$ mỗi bước**, tổng $O(NKD)$).
- **Communication & Agglomeration:**
  - Khi `init_parallel = 1`, bước cập nhật `min_dist_sq[i]` chạy song song với `reduction(+:total_dist_sq)` trong `#pragma omp parallel default(none)`.
  - Nếu `total_dist_sq <= 0.0` (các điểm còn lại trùng với tâm đã chọn), chọn đều ngẫu nhiên từ chỉ số chưa chọn (`chosen[i] == 0`).
  - Rút mẫu có trọng số dùng tổng tiền tố 2 mức (*per-thread partial sums* -> tổng toàn cục) để giữ kết quả tất định theo luồng/hạt giống hợp lý.

### 2.4. Pha 3 & 4 — Agglomeration, Mapping, Cân bằng tải & Dự toán bộ nhớ

#### Chiến lược lập lịch & đặc thù phần cứng
- **OpenMP trên Máy A2 (`i5-13420H` — 8 lõi / 12 luồng, kiến trúc hybrid 4 P-core + 4 E-core):**
  - Vì tốc độ P-core và E-core không đồng nhất, lịch `static` có thể xuất hiện hiện tượng *tail latency* ($T_{\text{idle}}$ ở `Barrier`) khi lõi E-core hoàn tất chậm hơn P-core ở $p > 4$ hoặc trên dữ liệu lệch cụm (`E08` `skewed`).
  - Đối chiếu trực tiếp 3 chiến lược: `static` (tận dụng locality tốt nhất), `dynamic(1024)` (cân bằng tải tốt giữa P/E-core và giảm `T_idle`, đổi lại tốn chi phí cấp phát chunk), và `guided(1024)` (cân bằng giữa overhead và thích nghi cuối vòng).
- **MPI (`kmeans_mpi`):** Phân hoạch khối $N / p$ liên tiếp cân bằng (các rank $r < N \bmod p$ nhận thêm `1` điểm) qua `MPI_Scatterv`, đảm bảo cả Assignment lẫn `MPI_Allreduce` không bị lệch tải tính toán ở dữ liệu đã trộn ngẫu nhiên.

#### Dự toán bộ nhớ thực tế (`Peak RSS`)
Với $p$ luồng OpenMP hoặc $p$ tiến trình MPI (cùng giữ bản sao $C_{\text{old}}, C_{\text{new}}$):

| Thành phần bộ nhớ | OpenMP (`thread_local` / `fused_padded_simd`) | MPI (`p` tiến trình, đo tổng qua `MPI_Reduce`) | Ví dụ `N=1.33M, D=12, K=128, p=8` |
| :--- | :--- | :--- | :--- |
| Ma trận dữ liệu `X` | $8 \cdot N \cdot D$ byte (dùng chung 1 bản) | Rank 0 giữ `8ND` lúc nạp + phân tán `8ND` trên `p` rank | OpenMP: `~127.8 MB`; MPI tổng: `~256 MB` |
| Mảng nhãn `labels` | $8 \cdot N$ byte (`uint64_t`) | Tổng $8 \cdot N$ byte chia trên $p$ rank | `~10.6 MB` |
| Bộ đệm tích lũy & tâm | $\approx p \cdot (K \cdot D + K) \cdot 8$ byte (+ đệm 64B) | $p \times (2KD + K) \cdot 8$ byte | `~0.1–0.2 MB` (nhỏ so với $X$, trừ khi $K, D$ rất lớn) |
| Chi phí runtime trên mỗi tiến trình | Dùng chung 1 tiến trình | $p$ bản sao tiến trình OS + MS-MPI buffers | Tạo chênh lệch rõ ràng trên bảng `Peak RSS` ở `E18` |

### 2.5. Giải đáp trực diện các điểm trọng tâm khi phản biện A2
- **Tại sao vòng `iter` ngoài cùng phải tuần tự, còn bên trong mới chia 2 vùng song song?** Giữa các vòng Lloyd có phụ thuộc dữ liệu mang vòng ($C^{(t)}$ đầu ra vòng $t$ là đầu vào vòng $t+1$), nên bắt buộc đồng bộ sau mỗi lần lặp. Khi số vòng chưa biết trước (`mode = tol`), chuẩn OpenMP **cấm dùng `break` thoát giữa chừng từ bên trong `#pragma omp for`**, vì vậy vòng `for (iter = 1..max_iter)` ngoài cùng phải chạy tuần tự để kiểm tra điều kiện hội tụ và `break` hợp lệ sau khi barrier của pha cập nhật đã kết thúc.
- **Xung đột xảy ra ở bước nào? Biến nào `shared`, biến nào riêng?** Khi xác định cụm gần nhất trên $N/p$ điểm, `X` và `c_old` chỉ đọc đồng thời (**CR**), còn `labels[i]` chỉ ghi riêng theo chỉ số $i$ (**EW**) $\rightarrow$ **0 xung đột**. Tranh chấp (**CW**) chỉ phát sinh khi nhiều luồng cùng cộng dồn vào `sum[k*D + d]` và `count[k]`. Trong vùng song song, `X`, `c_old`, `c_new` là **`shared`**; còn `local_sums[tid]`, `local_counts[tid]` là riêng theo luồng.
- **Tại sao không dùng luôn `reduction(+:...)` cho tâm cụm A2?** Bài A1 chỉ cộng một số vô hướng `double sum` nên `reduction(+:sum)` tối ưu; còn Bài A2 cần cộng dồn mảng kích thước **động ở runtime $K \cdot D$** (`std::vector<double>`). OpenMP không hỗ trợ `reduction` trực tiếp trên `std::vector`, còn *array section reduction* trên con trỏ thô khó chủ động căn lề `alignas(64)` từng luồng và dễ phát sinh chi phí cấp phát ẩn trong runtime.
- **Điều gì xảy ra khi vượt số lõi vật lý hoặc vượt tài nguyên RAM?** Nếu `p >` số lõi vật lý (`8` trên `i5-13420H`), chương trình **không sai logic** nhưng bão hòa/chậm lại do SMT dùng chung ALU trong lõi, *context switch*, tranh cache L1/L2 và *tail latency* giữa P-core/E-core. Nếu dữ liệu vượt L3 (`24 MB`) thì chuyển sang *memory-bound*; nếu vượt RAM vật lý sẽ gây *thrashing* hoặc ném `std::bad_alloc` (trả mã thoát `1`).

---

## 3. Thiết kế PCAM cho Bài A1 (Tích vô hướng 2 vector — Bổ trợ ở GĐ 6)

*(Ưu tiên toàn lực hoàn thiện và thuyết trình **Bài A2 — Chủ đề 6** cho ngày `21/12/2026`; phần thiết kế PCAM chi tiết của Bài A1 sẽ được bổ sung đồng bộ cùng cụm `T09–T14, T38` ở `GĐ 6` cho Báo cáo tổng hợp nộp sau `21/12`.)*
