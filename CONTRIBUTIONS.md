# Đóng góp của các thành viên (Contributions)

Theo dõi chi tiết và đối chiếu trực tiếp với lịch sử commit / Pull Request của từng tài khoản GitHub riêng trên nhánh `main`.

| Thành viên | Tài khoản GitHub | Nhánh làm việc | Phần việc phụ trách chính | Tỷ lệ đóng góp dự kiến |
| :--- | :--- | :--- | :--- | :---: |
| **Dương** | `TrnDuowg` | `duong` | Khởi tạo repo (`T01`), `docs/interface_contract.md` (`T02`), `Makefile` & `src/common/` (gồm target `mpi`, `test_asan`, `T03`) và GitHub Actions CI (`.github/workflows/ci.yml`), thiết kế PCAM (`docs/pcam_design.md`, `T07`), Bài A2 (`kmeans_seq`, `kmeans_seq_simd`, `init_forgy`, `kmeans_omp_thread_local`, `kmeans_omp_fused_padded_simd`, `kmeans_mpi`, `main_kmeans.cpp`, `main_kmeans_mpi.cpp`), bộ test biên & kiểm định đúng đắn A2/MPI (`tests/test_kmeans.cpp`, `tests/test_mpi.cpp`), `scripts/run_benchmarks.py` & chạy trọn bộ OFAT A2 + đối chiếu MPI (`E05–E16`, `E18`) trên Máy A2 (`i5-13420H`), kiểm tra tái lập sạch từ đầu (`T35`); **đồng tác giả Báo cáo & Slide** (phần PCAM, lõi A2, tối ưu tranh chấp, thực nghiệm A2 `4.2–4.4` & đối chiếu MPI `4.6`). | 50% |
| **Quỳnh Anh** | `hoquynhanh060705-netizen` | `quynhanh` | Chốt cấu hình Máy A1 & chuẩn hóa dữ liệu (`scripts/prepare_kaggle.py`, `scripts/gen_large_synthetic.py`, `data/sample/`), trọn bộ Bài A1 (`dot_seq`, `dot_seq_simd`, `dot_omp_false_sharing`, `dot_omp_padded`, `dot_omp_reduction`, `dot_mpi`, `tests/test_dot.cpp`) & chạy trọn bộ OFAT A1 + đối chiếu MPI (`E01–E04`, `E17`) trên Máy A1 (`i7-13620H`), `init_kmeanspp` (tuần tự & song song), bộ đệm log SSE & chế độ `tol`, `kmeans_omp_critical`/`kmeans_omp_atomic`, `scripts/plot_results.py` & toàn bộ biểu đồ OpenMP/MPI, hoàn thiện `README.md`, rà soát cuối `AI_USAGE.md` & `CONTRIBUTIONS.md`; **đồng tác giả Báo cáo & Slide** (phần mở đầu, dữ liệu, K-means++, thực nghiệm A1 `4.1`, hội tụ SSE `4.5` & Phụ lục C). | 50% |

## Ghi chú phối hợp chung
- Cả hai thành viên dùng tài khoản GitHub riêng, review chéo Pull Request trước khi merge vào `main`.
- **Báo cáo PDF/Word và Slide thuyết trình (`docs/report/`):** Cả Dương và Quỳnh Anh cùng viết, ghép nội dung (bao gồm phần đối chiếu OpenMP vs MPI ở `E17` và `E18`), rà soát chéo số liệu khớp CSV và tổng duyệt hỏi đáp vào tối `20/12/2026` cho buổi thuyết trình `21/12/2026`.
