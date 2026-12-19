# Nhật ký sử dụng AI (AI Usage Log)

Ghi nhận đầy đủ việc sử dụng công cụ AI trong quá trình thực hiện bài tập lớn theo yêu cầu minh bạch học thuật (Mục B.2). Mỗi mục cần gắn với Pull Request hoặc mã commit tương ứng.

## Phạm vi sử dụng AI
- **Vai trò của AI trong bài tập lớn (chỉ dùng tham khảo và hỗ trợ có kiểm soát):**
  - **Nhóm dùng AI để:** Tra cứu khái niệm và cấu trúc chuẩn (PCAM, OpenMP, tránh false sharing); phản biện kế hoạch thí nghiệm OFAT; gợi ý ca kiểm thử biên; giải thích lỗi biên dịch/sanitizer; tham khảo mẫu cấu hình ban đầu (`.gitignore`, `.gitattributes`, `CONTRIBUTING.md`, mẫu PR) và tham khảo gợi ý cho một vài đoạn mã kỹ thuật nhỏ.
  - **Nhóm trực tiếp tự làm:** Dương và Quỳnh Anh viết mã nguồn thuật toán A1 & A2 trong đó có sự trợ giúp của AI, tự xây dựng script xử lý dữ liệu/đo đạc/biểu đồ, tự đọc hiểu và chỉnh sửa lại mọi đoạn tham khảo, tự chạy toàn bộ bộ test (`mingw32-make test`, `mingw32-make debug`), trực tiếp thu số liệu thực nghiệm trên máy chuẩn Windows (MSYS2 UCRT64) và viết Báo cáo/Slide.
  - **Không sử dụng AI cho:** Giao AI viết trọn gói thuật toán hoặc toàn bộ bài tập lớn; dùng AI tạo số liệu, log hay biểu đồ giả; che giấu việc sử dụng AI; đưa khóa truy cập (`kaggle.json`, `.env*`) hay thông tin cá nhân lên dịch vụ công cộng.

## Lịch sử

Để tránh xung đột và trùng số thứ tự khi hai thành viên mở Pull Request song song trên hai nhánh riêng, nhật ký được tách theo từng thành viên với mã riêng (`D1, D2, ...` cho **Dương** trên nhánh `duong`; `QA1, QA2, ...` cho **Quỳnh Anh** trên nhánh `quynhanh`).

## Phần A — Dương (nhánh `duong`)

### D1
- Thời gian: 2026-20-11 – 2026-12-04
- Người sử dụng: Dương
- Công cụ/mô hình: Antigravity (Google DeepMind) + Phản biện chéo từ mô hình ngoài
- Mục đích: Thiết kế PCAM, lập kế hoạch OFAT và dựng khung repo ban đầu (`T01`).
- Prompt hoặc tóm tắt prompt: Chốt PCAM cho A1/A2 (K-means), phản biện cấu trúc repo/Makefile/Git và tạo bộ tệp khung.
- Kết quả: Chốt kế hoạch OFAT, Sheet 1 tab và 7 tệp khung (`.gitignore`, `.gitattributes`, `README.md`, `THIRD_PARTY_NOTICES.md`, `AI_USAGE.md`, `CONTRIBUTIONS.md`, `requirements.txt`).
- Phần đã sử dụng: Cấu trúc thư mục và bộ tệp cấu hình/tài liệu khung của `T01`.
- Chỉnh sửa của nhóm: Đổi lịch 02/12–25/12, tách nhánh `duong`/`quynhanh` qua Merge Commit, chốt dữ liệu A2 trước `T02`.
- Kiểm chứng: Rà cây thư mục và mẫu `.gitignore` (chặn dữ liệu lớn, `kaggle.json`, `.env*`, PDF; giữ `data/sample/*.bin`).
- Commit/issue liên quan: `025cf37`

### D2
- Thời gian: 2026-12-06
- Người sử dụng: Dương
- Công cụ/mô hình: Antigravity (Google DeepMind)
- Mục đích: Chuẩn hóa quy trình commit, biên dịch C++17/OpenMP và mẫu Pull Request.
- Prompt hoặc tóm tắt prompt: Tạo `CONTRIBUTING.md` và mẫu PR cho C++17/OpenMP, cập nhật phân công cùng viết Báo cáo/Slide.
- Kết quả: Tạo `CONTRIBUTING.md`, `.github/pull_request_template.md`; cập nhật `CONTRIBUTIONS.md`, `AI_USAGE.md`.
- Phần đã sử dụng: Toàn bộ `CONTRIBUTING.md` và `.github/pull_request_template.md` khớp mục B.1/B.2.
- Chỉnh sửa của nhóm: Bỏ thuật ngữ nội bộ không cần thiết, giữ Báo cáo và Slide là việc chung của cả hai.
- Kiểm chứng: Kiểm tra `git status`, khớp checklist C++17/OpenMP (`default(none)`, không `-ffast-math`, `make test`, `make asan`).
- Commit/issue liên quan: `e92dca7`

### D3
- Thời gian: 2026-12-07
- Người sử dụng: Dương
- Công cụ/mô hình: Antigravity (Google DeepMind)
- Mục đích: Đồng bộ Windows 11 MSYS2 UCRT64, chặn `tai_lieu_tham_khao/` và soạn `docs/interface_contract.md` (`T02`).
- Prompt hoặc tóm tắt prompt: Cập nhật `.gitignore`/`.gitattributes` và thiết kế phản biện chéo `docs/interface_contract.md` (`E01–E15`).
- Kết quả: Hoàn thiện `docs/interface_contract.md` (`BinHeader` 24B, `Dot/KMeansConfig/Result`, CLI, JSON/CSV, `E01–E15`), cập nhật `.gitignore`/`.gitattributes`.
- Phần đã sử dụng: Đặc tả `docs/interface_contract.md` và quy tắc chặn/LF trong `.gitignore`, `.gitattributes`.
- Chỉnh sửa của nhóm: Thêm 20 điểm kiểm soát biên (`!std::isfinite`, `limit_n/d`, `ddof=0`, `t_assign/t_update`, SSE trên `c_new`, `TIMEOUT` 120s cho `E07`).
- Kiểm chứng: `g++ -std=c++17 -O3 -Wall -Wextra -Werror -fsyntax-only` đạt `exit code 0`; `git status` xác nhận bỏ qua `tai_lieu_tham_khao/`.
- Commit/issue liên quan: `5b61941`, `b7f0e9c`, `394c383` (`T02`)

### D4
- Thời gian: 2026-12-07
- Người sử dụng: Dương
- Công cụ/mô hình: Antigravity (Google DeepMind)
- Mục đích: Mở rộng hợp đồng/Sheet cho gói MPI tinh gọn (`dot_mpi`, `kmeans_mpi`) và kiểm chứng MS-MPI trên Windows 11.
- Prompt hoặc tóm tắt prompt: Thêm đặc tả MPI (`E17`, `E18`) cho A1 (`MPI_Reduce`) và A2 (`MPI_Bcast` + `MPI_Allreduce`, đo `t_comm_ms`) tại `N=1e6, D=12, K=32/128`.
- Kết quả: Cập nhật `docs/interface_contract.md` (`mpi`/`test_mpi`, `t_comm_ms`, tổng Peak RSS, `E17`/`E18`) và Sheet (`T38–T40`, `E17–E18`, mục `4.6`).
- Phần đã sử dụng: Đặc tả mở rộng MPI và lược đồ JSON/CSV cập nhật trong `docs/interface_contract.md`.
- Chỉnh sửa của nhóm: Giới hạn gói MPI còn `E17–E18`, tách target `mpi` không gắn `-fopenmp`, giữ hạn `21/12/2026` và tỷ lệ `50/50`.
- Kiểm chứng: `g++ -fsyntax-only` đạt `exit code 0`; `mpiexec.exe -n 4` chạy thử `MPI_Bcast`/`Scatterv`/`Allreduce`/`Reduce` đạt `exit code 0`.
- Commit/issue liên quan: `ebeb1bb` (`218af1b` trên `main`)

### D5
- Thời gian: 2026-12-07
- Người sử dụng: Dương
- Công cụ/mô hình: Antigravity (Google DeepMind)
- Mục đích: Đồng bộ `CONTRIBUTIONS.md`, `README.md` và rubric `R09`/`R12` trên Sheet với `docs/interface_contract.md` và WBS/OFAT.
- Prompt hoặc tóm tắt prompt: Khớp phân công `T21`/OFAT A2 (Dương) và A1/data/`plot_results.py` (Quỳnh Anh), thống nhất `scripts/run_benchmarks.py` và hạn `21/12/2026`.
- Kết quả: Cập nhật `CONTRIBUTIONS.md`, `README.md` (máy `i7-13620H`, nhánh MPI) và `R09`/`R12` trên `KeHoach_TheoDoi`.
- Phần đã sử dụng: Nội dung đồng bộ phân công, cấu hình 2 máy chuẩn và đường dẫn `scripts/run_benchmarks.py`.
- Chỉnh sửa của nhóm: Giữ tỷ lệ `50% / 50%`, điền GitHub ID `hoquynhanh060705-netizen`, xóa sạch dấu vết `run_benchmarks.sh` và `24/12/2026`.
- Kiểm chứng: Quét toàn repo (`CONTRIBUTIONS.md`, `README.md`, `docs/`, `.github/`) và Google Sheet không còn `run_benchmarks.sh` hay `24/12`.
- Commit/issue liên quan: `d1b9f5c` (`8fef531` trên `main`)

### D6
- Thời gian: 2026-12-07
- Người sử dụng: Dương
- Công cụ/mô hình: Antigravity (Google DeepMind)
- Mục đích: Gộp nhánh `origin/quynhanh` vào `main`, tách `AI_USAGE.md` thành Phần A (`D*`) / Phần B (`QA*`) và đồng bộ quy ước.
- Prompt hoặc tóm tắt prompt: Xử lý xung đột merge (`1057940`, `857fc84`), tách mã `D*`/`QA*` tránh trùng số và ghép mục `§8.1` cấu hình máy chuẩn.
- Kết quả: Merge xong `origin/quynhanh` vào `main`; cập nhật `AI_USAGE.md`, `docs/interface_contract.md` (`§8.1`), `docs/contributing_guide.md` và mẫu PR.
- Phần đã sử dụng: Cấu trúc tách `D*`/`QA*` và nội dung `§8.1` từ nhánh `quynhanh`.
- Chỉnh sửa của nhóm: Giữ nguyên nội dung gốc các mục, chỉ đổi mã sang `D1..D6` / `QA1` và bổ sung MS-MPI vào `§8.1`.
- Kiểm chứng: Xác nhận không còn conflict marker Git (`<<<<<<<`, `=======`, `>>>>>>>`) và đọc kiểm Sheet (`B20 = 0`, đủ log B.1/B.2).
- Commit/issue liên quan: Merge `origin/quynhanh` vào `main` (`T08`)

### D7
- Thời gian: 2026-12-07
- Người sử dụng: Dương
- Công cụ/mô hình: Antigravity (Google DeepMind)
- Mục đích: Triển khai `Makefile` và thư viện `src/common/` (`bin_io`, `timer`, `memory`, `cli`) kèm unit test cho `T03`.
- Prompt hoặc tóm tắt prompt: Hiện thực hóa 6 target biên dịch, kiểm tra `BinHeader` 24B, lọc `NaN`/`Inf`, `steady_clock`, `Peak RSS` và CLI exit code `0/1/2/3`.
- Kết quả: Tạo `Makefile`, `src/common/{bin_io,timer,memory,cli}.hpp`, `tests/test_common.cpp` và `tests/test_common_mpi.cpp` (`LF`, `CR = 0`).
- Phần đã sử dụng: Khung `Makefile` đa nền tảng, bộ header `src/common/` và hai bộ kiểm thử `T03`.
- Chỉnh sửa của nhóm: Bổ sung `errno == ERANGE` bắt underflow `--tol 1e-400`, reset `schedule` ở nhánh `Mpi` trong `cli.hpp` và thêm test tương ứng.
- Kiểm chứng: Trên Win11 MSYS2: `mingw32-make seq seq_simd omp mpi debug`, `test` (4 target), `test_mpi` (`ranks=2, 4`) đều PASS; `mingw32-make -n asan` exit `0`.
- Commit/issue liên quan: Nhánh `duong` merge vào `main` (`T03`)

### D8
- Thời gian: 2026-12-07
- Người sử dụng: Dương
- Công cụ/mô hình: Antigravity (Google DeepMind)
- Mục đích: Thiết kế PCAM trọng tâm A2 (`docs/pcam_design.md`, `T07`) và triển khai lõi tuần tự/SIMD/Forgy (`T15`).
- Prompt hoặc tóm tắt prompt: Viết tài liệu PCAM 4 pha, tạo 6 tệp `src/kmeans/` (`forgy`, `seq`, `seq_simd`), `tests/test_kmeans_base.cpp` và rà soát 5 trục.
- Kết quả: Tạo `docs/pcam_design.md` (124 dòng), 6 tệp `src/kmeans/`, `tests/test_kmeans_base.cpp` và cập nhật `Makefile` (`LF`, `CR = 0`).
- Phần đã sử dụng: Tài liệu PCAM A2, kiểu/biến thể `kmeans_{types,variants,common}`, `init_forgy` O(K) và kernel `seq` / `seq_simd`.
- Chỉnh sửa của nhóm: Đổi phép nhân nghịch đảo thành chia IEEE 754 trực tiếp, kiểm tra `InitMethod` trước cấp phát, thêm ca biên `N=D=K=1`, `tol` và 3 file mẫu PR #7.
- Kiểm chứng: `mingw32-make clean && seq seq_simd omp mpi debug && test && test_mpi` đều PASS (gồm `_GLIBCXX_DEBUG` và `ranks=2, 4`).
- Commit/issue liên quan: Nhánh `duong` merge vào `main` (`T07`, `T15`)

### D9
- Thời gian: 2026-12-07
- Người sử dụng: Dương
- Công cụ/mô hình: Antigravity (Google DeepMind)
- Mục đích: Đồng bộ `CONTRIBUTIONS.md` và Sheet Mục 9 sau khi Quỳnh Anh nhận `T09` (`dot_seq`, `dot_seq_simd`).
- Prompt hoặc tóm tắt prompt: Đối chiếu `T09–T14`, `T38`, `E01–E04`, `E17` trên `KeHoach_TheoDoi` để cập nhật đúng phần chuyển giao của `T09`.
- Kết quả: Chuyển `dot_seq`, `dot_seq_simd` sang hàng Quỳnh Anh trong `CONTRIBUTIONS.md` và cập nhật `KeHoach_TheoDoi!I137:I138`.
- Phần đã sử dụng: Bảng đối chiếu chéo phân công giữa `KeHoach_TheoDoi` và `CONTRIBUTIONS.md`.
- Chỉnh sửa của nhóm: Giữ nguyên tỷ lệ `50% / 50%` và các mục chưa đổi (`T10`, `T12` của Dương; `T11`, `T13`, `T14`, `T38` của Quỳnh Anh).
- Kiểm chứng: Đọc lại `KeHoach_TheoDoi!A136:I140` và đối chiếu từng tên tệp/hàm trong `CONTRIBUTIONS.md` khớp hoàn toàn.
- Commit/issue liên quan: Nhánh `duong` merge vào `main` (đồng bộ `T09`)

### D10
- Thời gian: 2026-12-07
- Người sử dụng: Dương
- Công cụ/mô hình: Antigravity (Google DeepMind)
- Mục đích: Triển khai `kmeans_omp_thread_local` (`T19`), `test_kmeans.cpp` (`T18`) và CI `ASan`/`UBSan` trên Linux.
- Prompt hoặc tóm tắt prompt: Viết `run_kmeans_omp_thread_local` (`default(none)`, `schedule(runtime)`, căn lề 64B), `tests/test_kmeans.cpp`, `test_asan` và `.github/workflows/ci.yml`.
- Kết quả: Tạo `src/kmeans/kmeans_omp.cpp`, `tests/test_kmeans.cpp`, `.github/workflows/ci.yml`; cập nhật `Makefile` (`test_kmeans_debug`, `test_asan`) và `.gitattributes`.
- Phần đã sử dụng: Khung 2 pha với `Aligned64Allocator`, bộ kiểm thử tích hợp/oracle `T18` và workflow CI `ubuntu-latest`.
- Chỉnh sửa của nhóm: Dùng bộ đệm phẳng 64B tránh false sharing/UB, giới hạn theo `omp_get_thread_limit()`, bảo toàn `t_compute_ms >= t_assign_ms + t_update_ms + t_comm_ms`, lọc đuôi file khi check LF.
- Kiểm chứng: Trên Win11 MSYS2: `9/9` test binary (gồm `test_kmeans_debug`) và `test_mpi` (`ranks=2, 4`) PASS; `make -n asan` / `test_asan` exit `0`; `CR = 0`.
- Commit/issue liên quan: Nhánh `duong` (`T18`, `T19`, CI `ASan`/`UBSan`)

### D11
- Thời gian: 2026-12-07
- Người sử dụng: Dương
- Công cụ/mô hình: Antigravity (Google DeepMind)
- Mục đích: Triển khai biến thể 1-pass `kmeans_omp_fused_padded_simd` (`T21`) và mở rộng `tests/test_kmeans.cpp`.
- Prompt hoặc tóm tắt prompt: Viết `run_kmeans_omp_fused_padded_simd` gộp gán cụm + tích lũy cục bộ căn lề 64B (`#pragma omp simd`), nối Pha 2 tính SSE trên `c_new`.
- Kết quả: Cập nhật `src/kmeans/kmeans_omp.cpp` (`T21`), `tests/test_kmeans.cpp` (ma trận ca biên/lịch/3 file mẫu) và `AI_USAGE.md` (`D11`).
- Phần đã sử dụng: `ThreadLocalScratch` (bước 64B), `merge_single_cluster` và `run_kmeans_omp_fused_padded_simd` với `default(none)`, `schedule(runtime)`, `omp simd`.
- Chỉnh sửa của nhóm: Tách helper tránh trùng code, truyền `phase1_threads` sang Pha 2 tránh lệch team size, kiểm tra rỗng/`NaN`/`Inf` đối xứng và xóa ghi chú thừa.
- Kiểm chứng: `9/9` test binary và `test_mpi` (`ranks=2, 4`) PASS; đạt biến môi trường `OMP_THREAD_LIMIT={1,2}`, `OMP_DYNAMIC=TRUE`; biên dịch `-DTARGET_SEQ/SEQ_SIMD/MPI` exit `0`; `CR = 0`.
- Commit/issue liên quan: Nhánh `duong` (`T21`)

### D12
- Thời gian: 2026-12-08
- Người sử dụng: Dương
- Công cụ/mô hình: Antigravity (Google DeepMind)
- Mục đích: Đồng bộ `CONTRIBUTIONS.md`, Sheet Mục 9 và rút gọn nhật ký `D1..D11`.
- Prompt hoặc tóm tắt prompt: Chuyển `T10`/`T12` sang Quỳnh Anh, thêm CI/`test_asan` cho Dương, giữ `50% / 50%` và rút gọn trọng tâm `D1..D11`.
- Kết quả: Cập nhật `CONTRIBUTIONS.md`, `KeHoach_TheoDoi!I137:I138` (`17` Core/người) và `AI_USAGE.md` (`D1..D12`).
- Phần đã sử dụng: Bảng đối chiếu phân công từ WBS `KeHoach_TheoDoi` và mẫu rút gọn nhật ký B.2.
- Chỉnh sửa của nhóm: Rà khớp tên file/task, rút gọn `D1..D11`, giữ nguyên `QA1..QA3`, `## Tuyên bố` và tỷ lệ `50% / 50%`.
- Kiểm chứng: Đọc lại `KeHoach_TheoDoi!I137:I138`, kiểm tra `git diff`, xác nhận `CR = 0`.
- Commit/issue liên quan: Nhánh `duong` (đồng bộ `CONTRIBUTIONS.md` & `AI_USAGE.md`)

### D13
- Thời gian: 2026-12-09
- Người sử dụng: Dương
- Công cụ/mô hình: Antigravity (Google DeepMind)
- Mục đích: Hoàn thiện `T18` trong `tests/test_kmeans.cpp` sau khi ghép `T16` (`init_kmeanspp`), `T17` (`write_sse_log`) và `T20` (`omp_critical`/`omp_atomic`).
- Prompt hoặc tóm tắt prompt: Bổ sung kiểm thử tích hợp `KMeansPP` (tuần tự/song song, tách nhóm lệch, rơi về đều khi `total <= 0`, `N < threads`) và `write_sse_log` (`FixedIter`/`Tol`/ghi đè `trunc`/từ chối `NaN`), kèm rà soát chéo `code-reviewer` và `test-engineer`.
- Kết quả: Hoàn thiện `tests/test_kmeans.cpp` (bỏ `TODO` cũ, đồng bộ phủ đủ 6 runner `seq`/`seq_simd`/`omp_*`) và ghi `AI_USAGE.md` (`D13`).
- Phần đã sử dụng: Bộ kiểm thử `test_kmeanspp_integration`, `test_sse_log_integration`, oracle kiểm tra `Tol` (`prev_sse < 1.0`, `max_iter=2`, cụm `0` rỗng) và ánh xạ `kmeans_types.hpp`.
- Chỉnh sửa của nhóm: Sau lần chạy đầu phát hiện kiểm tra `==` dưới lịch `Dynamic` lệch 1 vài ULP phép cộng thực nên tách kiểm tra tất định bitwise riêng cho `init_centroids(KMeansPP)` và giữ ngưỡng `< 1e-6` cho Lloyd; vá tiếp lỗi parser CSV (`stoull`/`stod`), rào chỉ số dưới `_GLIBCXX_DEBUG`, kiểm tra `NaN` không ghi đè tệp cũ và rà lại với `code-reviewer` đạt `Verdict: Ship`.
- Kiểm chứng: Trên Win11 MSYS2 UCRT64: `mingw32-make -j4 seq seq_simd omp mpi debug`, `mingw32-make test` (`9/9` binary gồm `test_kmeans` và `test_kmeans_debug` `[PASS]`), `mingw32-make test_mpi` (`ranks=2, 4` `[PASS]`), `OMP_THREAD_LIMIT={1,2}` + `OMP_DYNAMIC=TRUE` `[PASS]`, `mingw32-make -n asan/test_asan` exit `0`, và `CR = 0`.
- Commit/issue liên quan: Nhánh `duong` (`T18`)

### D14
- Thời gian: 2026-12-09
- Người sử dụng: Dương
- Công cụ/mô hình: Antigravity (Google DeepMind)
- Mục đích: Hoàn thiện `T22`: rà soát race/`default(none)` và tái cấu trúc helper chung cho `kmeans_omp.cpp`, mở rộng ma trận kiểm thử `init_kmeanspp` song song & 4 biến thể K-means theo `FixedIter=20` / `Tol=1e-6`, và chuẩn bị CI `ASan`/`UBSan`.
- Prompt hoặc tóm tắt prompt: Thiết kế kế hoạch `/plan`, chốt hướng tái cấu trúc `assign_clusters_omp` + đồng nhất `t_compute_ms` ở `seq`/`seq_simd`, mở rộng kiểm thử `p = 1..lõi vật lý..SMT` (`FixedIter=20`, `Tol=1e-6`, `OMP_THREAD_LIMIT={1,2}`), rà soát chéo bằng `code-reviewer` + `test-engineer`, đẩy lên `duong` chờ Linux CI.
- Kết quả: Hoàn thành chỉnh sửa `src/kmeans/kmeans_omp.cpp`, `src/kmeans/kmeans_seq.cpp`, `src/kmeans/kmeans_seq_simd.cpp`, `tests/test_kmeans_base.cpp`, `tests/test_kmeans.cpp`, `.github/workflows/ci.yml` (`OMP_WAIT_POLICY: PASSIVE`) và ghi `AI_USAGE.md` (`D14`).
- Phần đã sử dụng: Helper `point_sq_dist`/`assign_clusters_omp`, ma trận kiểm thử `test_fixed_iter_and_tol_equivalence` (`verify_omp_fixed_iter_equivalence`) và các ca biên `init_kmeanspp` song song (`dup`, `three_dup`, `two_groups`, `huge`).
- Chỉnh sửa của nhóm: Kẹp `compute_ms` theo tổng thành phần trong `kmeans_seq.cpp`/`kmeans_seq_simd.cpp` để đồng nhất invariant timer nghiêm ngặt; tách ca hòa chính xác `m_exact_tie` khỏi ca khử thực nhạy thứ tự cộng `m_fp_tie`; thêm `empty_then_recaptured` dưới `N < threads` và đạt `Verdict: Ship` từ `code-reviewer`.
- Kiểm chứng: Trên Win11 MSYS2 UCRT64: `CR=0` trên 6 file, `default(none)` trên 11/11 `#pragma omp parallel`, `-DTARGET_SEQ`/`-DTARGET_MPI -fsyntax-only` OK, `mingw32-make -j4 seq seq_simd omp mpi debug`, `mingw32-make test` (9/9 PASS), `mingw32-make test_mpi` (`ranks=2,4` PASS), `OMP_THREAD_LIMIT={1,2}` + `OMP_DYNAMIC=TRUE` PASS, `mingw32-make -n asan/test_asan` exit `0`; `test_asan` thực thi trên Linux CI.
- Commit/issue liên quan: Nhánh `duong` (`T22`)

### D15
- Thời gian: 2026-12-09
- Người sử dụng: Dương
- Công cụ/mô hình: Antigravity (Google DeepMind)
- Mục đích: Hoàn thiện `T23`: xây dựng CLI `src/kmeans/main_kmeans.cpp`, harness `scripts/run_benchmarks.py`, bộ kiểm thử đầu cuối CLI/unit Python `tests/test_kmeans_cli_and_bench.py` và chạy thử `N=100k`.
- Prompt hoặc tóm tắt prompt: Lập `/plan` bám sát `docs/interface_contract.md`, chốt lưu kết quả `smoke_n100k` ra thư mục tạm `build/smoke_results/` (chỉ commit `machine_a2_i5_13420h.json`) và mặc định `OMP_PROC_BIND=close`, `OMP_PLACES=cores` cho OpenMP; rà soát bằng `code-reviewer` + `test-engineer`.
- Kết quả: Tạo mới `src/kmeans/main_kmeans.cpp`, `scripts/run_benchmarks.py`, `tests/test_kmeans_cli_and_bench.py`, `results/raw/machine_a2_i5_13420h.json`, cập nhật `.github/workflows/ci.yml` và ghi `AI_USAGE.md` (`D15`).
- Phần đã sử dụng: CLI 26-key JSON & `--sse-log` theo thứ tự sau tính toán; harness thuần stdlib trích xuất CPU/RAM/OS/`_OPENMP`/Makefile flags, tính `rel_sse_diff_seq`, `TIMEOUT 120s`, và tổng hợp `median`/`IQR`/`std`/`speedup`/`Peak RSS`.
- Chỉnh sửa của nhóm: Bắt và sửa bug từ review khi `TIMEOUT`/`ERROR_*` làm rỗng `n`/`d` gây tách nhóm `PARTIAL_TIMEOUT` (đọc header 24 byte qua `sha256_and_dims`), sửa ghi LF tường minh (`newline="\n"`) cho `machine_<id>.json` trên Windows, tách `E16` khỏi `--suite a2`, hỗ trợ `--warmup > 1` và mở rộng từ 10 lên 16 tests E2E/unit đạt `Verdict: Ship`.
- Kiểm chứng: Trên Win11 MSYS2 UCRT64: `CR=0` trên toàn bộ file sửa/tạo, `py_compile` OK, `python tests/test_kmeans_cli_and_bench.py` (`16/16` OK), `mingw32-make test` (`9/9` PASS), `mingw32-make test_mpi` (`ranks=2,4` PASS), và chạy thử `smoke_n100k` (`36` dòng A2 + SSE logs) trên `electric_motor_n100000_d12.bin`; Linux CI kiểm chứng song song trên `duong`.
- Commit/issue liên quan: Nhánh `duong` (`T23`)

### D16
- Thời gian: 2026-12-09
- Người sử dụng: Dương
- Công cụ/mô hình: Antigravity (Google DeepMind)
- Mục đích: Hoàn thiện `T24` (Ca 1): gia cố script benchmark qua `/doubt-driven-development` và chạy Sweep 1 (`E05`) cùng Sweep 2 (`E06–E08`) trên máy chuẩn `a2_i5_13420h`.
- Prompt hoặc tóm tắt prompt: Lập `/plan` kèm phản biện đối kháng `/doubt-driven-development` trước khi đo; gia cố `scripts/run_benchmarks.py` (`OMP_*` sanitization, `--p-opt auto` ưu tiên lõi vật lý nếu lệch `< 3%`, dừng sớm & fallback `E07`), cập nhật CI, chạy `E05–E08` (`1 nháp + 7 đo`) trên `i5-13420H` và rà soát `code-reviewer`.
- Kết quả: Chạy xong toàn bộ `E05–E08` (`288` dòng thô trong `results/raw/a2_kmeans_runs.csv`, `36/36` nhóm `OK` với `num_runs=7` trong `results/summary/a2_summary.csv`, `results/raw/machine_a2_i5_13420h.json` tại SHA sạch `0ec608a`), chốt `p_opt=12` và ghi `AI_USAGE.md` (`D16`).
- Phần đã sử dụng: `scripts/run_benchmarks.py` (`--p-opt auto`, `select_p_opt_from_e05`, `build_child_env`), `scripts/gen_large_synthetic.py` (sinh 2 tập `1M` `uniform`/`skewed` cho `E08`) và `tests/test_kmeans_cli_and_bench.py`.
- Chỉnh sửa của nhóm: Trước khi đo tách commit gia cố `0ec608a` để tránh `-dirty`, bổ sung `--p-opt auto` (`omp_fused_padded_simd` ở `p=12` đạt `463.93 ms` nhanh hơn `p=8` `514.41 ms` khoảng `9.81%`) và dọn `OMP_*` rò rỉ; sau review `code-reviewer` thêm `max_iter` vào khóa `compute_rel_sse_diff_seq`, lọc `seq` theo `--variants` ở fallback `E07`, và chặn `NaN`/`Infinity` bằng `parse_constant` trong `run_single_invocation`.
- Kiểm chứng: Trên `i5-13420H`: `E05–E08` đạt `36/36` nhóm `OK` (`7` lượt đo/nhóm, không `TIMEOUT` ở trần `120s`), `max(rel_sse_diff_seq) = 5.55e-14 < 1e-6`, `CR=0` trên toàn bộ tệp; chạy lại `py_compile`, `tests/test_kmeans_cli_and_bench.py` (`18/18` OK), `mingw32-make test` (`9/9` PASS) và `mingw32-make test_mpi` sau lần sửa cuối; kiểm chứng tiếp trên Linux CI nhánh `duong`.
- Commit/issue liên quan: Nhánh `duong` (`T24`)

### D17
- Thời gian: 2026-12-10
- Người sử dụng: Dương
- Công cụ/mô hình: Antigravity (Google DeepMind)
- Mục đích: Hoàn thiện `T25` (Ca 2): chạy Sweep 3 (`E09–E11`: `N`), Sweep 4 (`E12`: `D`), Sweep 5 (`E13`: `K` và `Peak RSS` / `O(pKD)`) cùng Sweep mở rộng `E16` (`D={8,32,64}` synthetic uniform) trên máy chuẩn `a2_i5_13420h` với `p_opt=12`.
- Prompt hoặc tóm tắt prompt: Lập `/plan` kèm phản biện đối kháng `/doubt-driven-development`; gia cố `scripts/run_benchmarks.py` tránh ghi `machine_<id>.json` sớm gây `-dirty` khi lỗi prerequisite; phát hiện trôi E-core/EcoQoS ở lần chạy nền đầu tiên (`+42%` ở `seq`), bổ sung `--win-high-priority` (`HIGH_PRIORITY_CLASS`) và đo lại sạch trong điều kiện chuẩn, kèm bảng RAM `O(pKD)` và biểu đồ kiểm chứng trong `scratch/`.
- Kết quả: Chạy xong toàn bộ `E09–E13` và `E16` tại SHA sạch `cbe0dc9` (`360` dòng thô mới, nâng `results/raw/a2_kmeans_runs.csv` lên `648` dòng và `results/summary/a2_summary.csv` lên `81` nhóm với `45/45` nhóm mới đạt `OK`, `num_runs=7`, bảo toàn nguyên vẹn `288` dòng `E05–E08`), cập nhật `results/raw/machine_a2_i5_13420h.json` và ghi `AI_USAGE.md` (`D17`).
- Phần đã sử dụng: `scripts/run_benchmarks.py` (`--p-opt 12 --append --win-high-priority`, `resolve_win_creationflags`, `write_machine_metadata`), `scripts/gen_large_synthetic.py` (sinh `synthetic_uniform_n1000000_d{8,32,64}_k32.bin`) và `tests/test_kmeans_cli_and_bench.py`.
- Chỉnh sửa của nhóm: Sau phản biện `/doubt-driven-development` tách 2 prep commit sạch (`59f2eb7`, `cbe0dc9`) trước khi đo; phát hiện & loại bỏ hiện tượng Windows 11 đẩy tiến trình nền đơn luồng sang E-core (`iqr` `E13 K=128 seq_simd` giảm từ `7057 ms` xuống `174 ms`, `E16 D=64 seq` từ `8414 ms` xuống `67 ms`); đối chiếu `Peak RSS` (`15.3–502.1 MiB`) với cấp phát `O(pKD)` (`9.8–156.0 KiB`) và tính `GB/s` dẫn xuất cho `E16` mà không phá lược đồ 35/39 cột.
- Kiểm chứng: Trên `i5-13420H` (`cbe0dc9`): `E05–E08` nguyên vẹn `100%`, `E09–E13 + E16` đạt `45/45` nhóm `OK`, `max(rel_sse_diff_seq) = 2.91e-14 < 1e-6`, `bin_sha256` khớp `electric_motor_stats.json`, `CR=0`; kiểm tra lại `py_compile`, `tests/test_kmeans_cli_and_bench.py`, `mingw32-make test`, `mingw32-make test_mpi` và Linux CI trên nhánh `duong`.
- Commit/issue liên quan: Nhánh `duong` (`T25`)

### D18
- Thời gian: 2026-12-10
- Người sử dụng: Dương
- Công cụ/mô hình: Antigravity (Google DeepMind)
- Mục đích: Hoàn thiện `T26` (Ca 3): chạy `E14` (tốc độ khởi tạo `init_kmeanspp` tuần tự vs song song) và `E15` (Sweep 6 chất lượng hội tụ `5` seeds `42..46`, `tol=1e-6`, `max_iter=100`, `--sse-log`) trên máy chuẩn `a2_i5_13420h`.
- Prompt hoặc tóm tắt prompt: Lập `/plan` theo `docs/interface_contract.md` kèm phản biện đối kháng `/doubt-driven-development`; giữ nguyên mã nguồn tại `3d4ed25`, build tuần tự tránh race `MKDIR_P`, chạy `E14 + E15` (`1 nháp + 7 đo`, `--p-opt 12 --append --win-high-priority`), audit `140` file SSE log, bảng Speedup `t_init` và `time-to-quality` theo từng `seed`.
- Kết quả: Chạy xong `E14` (`96` dòng mới, `12` nhóm summary `num_runs=7`) và `E15` (`160` dòng mới, `4` nhóm summary gộp `5` seeds với `num_runs=35`, kèm `140` file CSV trong `results/raw/sse/`) tại SHA sạch `3d4ed25`, nâng `results/raw/a2_kmeans_runs.csv` lên `904` dòng (bảo toàn `100%` `648` dòng cũ) và `results/summary/a2_summary.csv` lên `97` nhóm; cập nhật `results/raw/machine_a2_i5_13420h.json` và `AI_USAGE.md` (`D18`).
- Phần đã sử dụng: `scripts/run_benchmarks.py` (`--exp E14 E15 --p-opt 12 --append --win-high-priority`), `src/kmeans/kmeans_init.cpp` (`init_kmeanspp`), `src/kmeans/sse_log.hpp` (`--sse-log`) và `tests/test_kmeans_cli_and_bench.py`.
- Chỉnh sửa của nhóm: Qua `/doubt-driven-development` phát hiện và tách bảng kiểm chứng riêng cho `E14` Speedup thực tế trên `t_init_ms` (`2.15x–3.09x` vs `seq`; `2.20x–3.02x` vs `omp p=1`) thay cho `speedup_vs_seq_median` trên `t_compute` của `1` vòng Lloyd (`5.12x–5.67x`), đồng thời lập bảng `E15` chi tiết theo từng `seed` báo cáo trạng thái `converged` (`forgy` hội tụ cả `5/5` seeds ở `66–90` vòng; `kmeanspp` đạt SSE thấp hơn nhưng chạm trần `max_iter=100` ở seeds `42, 46`) và `time-to-quality` (tính từ `t_init + t_compute`).
- Kiểm chứng: Trên `i5-13420H` (`3d4ed25`): `648` dòng `E05–E13, E16` nguyên vẹn `100%`, `256` dòng mới `E14 + E15` đạt `OK`, `140/140` file `results/raw/sse/*.csv` đạt `CR=0`, `17` cột, khớp `iters_done`/`final_sse` và `0` bước không đơn điệu; kiểm tra lại `CR=0` trên toàn bộ `144` file, `py_compile`, `tests/test_kmeans_cli_and_bench.py`, `mingw32-make test`, `mingw32-make test_mpi` tại `3d4ed25` trước khi đẩy lên `duong` để chạy Linux CI.
- Commit/issue liên quan: Nhánh `duong` (`T26`)

### D19
- Thời gian: 2026-12-10
- Người sử dụng: Dương
- Công cụ/mô hình: Antigravity (Google DeepMind)
- Mục đích: Hoàn thiện `T39`: cài đặt `src/kmeans/kmeans_mpi.cpp`, CLI `src/kmeans/main_kmeans_mpi.cpp` (`bin/mpi/kmeans_mpi_cli`) và bộ kiểm thử MPI đa tiến trình `tests/test_mpi.cpp` (kèm E2E MPI trong `tests/test_kmeans_cli_and_bench.py`).
- Prompt hoặc tóm tắt prompt: Lập `/plan` theo `docs/interface_contract.md` kèm phản biện đối kháng `/doubt-driven-development`; xử lý đồng bộ ngoại lệ 2 chặng (`init_centroids` tràn `1e200`, `nullptr`, `variant != Mpi`), đồng bộ `stop_flag` từ Rank 0 ở mode `tol`, đo `t_comm_ms` và tổng `Peak RSS` qua `MPI_Reduce` trên `p` tiến trình, tách `test_mpi` khỏi `T38` (`dot_mpi.cpp`) trong `Makefile`, triển khai theo TDD (Red trước Green) và rà soát qua `code-reviewer`.
- Kết quả: Tạo mới `src/kmeans/kmeans_mpi.cpp`, `src/kmeans/main_kmeans_mpi.cpp`, `tests/test_mpi.cpp`; cập nhật `Makefile`, `src/kmeans/kmeans_common.hpp`, `src/kmeans/main_kmeans.cpp`, `tests/test_kmeans_cli_and_bench.py` và ghi `AI_USAGE.md` (`D19`).
- Phần đã sử dụng: `run_kmeans_mpi` (`MPI_Scatterv` dùng `MPI_Type_contiguous` bọc RAII `MpiDatatypeGuard`, `MPI_Allreduce` cho `sums` / `counts+changed` / `sse`, `MPI_Gatherv(labels)`, `MPI_Reduce(SUM)` cho `peak_rss_bytes`), `main_kmeans_mpi.cpp` (`MpiSessionGuard`, đồng bộ `io_exit` và `final_exit` sau `--sse-log`), và suite `tests/test_mpi.cpp`.
- Chỉnh sửa của nhóm: Sau phản biện `/doubt-driven-development` và rà soát của `code-reviewer`: thêm tách `.o` (`test_mpi_kmeans.o` / `test_mpi_all.o -DHAS_DOT_MPI`) + liên kết `build/test/kmeans/kmeans_seq.o` (`CXXFLAGS_SEQ`) trong `Makefile`, tự động ưu tiên `C:\msys64\ucrt64\bin` trong `RUN_MPI_BIN` trên Windows và chạy đủ `1, 2, 4` rank; vá `MpiDatatypeGuard` giải phóng `type_` nếu `MPI_Type_commit` lỗi, bỏ trích dẫn nhiệm vụ `(T39)` trong comment, bổ sung test `--threads={np_val}`, `stale --sse-log`, `K=0`, `initial_centroids` sai kích thước và `Tol` chưa hội tụ.
- Kiểm chứng: Clean build `mingw32-make clean && mingw32-make seq seq_simd omp mpi debug` PASS (không cảnh báo); `mingw32-make test` (9/9 binary) PASS; `mingw32-make test_mpi` PASS cả `test_common_mpi` lẫn `test_mpi` ở `ranks = 1, 2, 4`; `python -m py_compile scripts/*.py tests/*.py` OK; `python tests/test_kmeans_cli_and_bench.py -v` PASS `19/19` tests (gồm E2E `kmeans_mpi_cli` ở `p = 1, 2` và exit codes `1/2/3`); kiểm tra `CRLF = False` trên mọi tệp sửa/tạo; ASan/UBSan và OpenMPI `ubuntu-latest` chạy trên GitHub Actions CI khi push.
- Commit/issue liên quan: Nhánh `duong` (`T39`)

### D20
- Thời gian: 2026-12-17
- Người sử dụng: Dương
- Công cụ/mô hình: Antigravity (Google DeepMind)
- Mục đích: Chuyển đổi hoàn toàn bộ dữ liệu benchmark Bài A2 từ *Electric Motor Temperature* (`1.33M x 12`) sang bộ dữ liệu **SUSY** (`5,000,000 x 18`, Kaggle `janus137/supersymmetry-dataset`, `CC BY 4.0`) để thời gian chạy tuần tự đạt `>= 10s`, đo lại sạch `E05–E16` trên `a2_i5_13420h` và tái tạo toàn bộ bảng số liệu, 11 biểu đồ và tài liệu thiết kế.
- Prompt hoặc tóm tắt prompt: Xóa dữ liệu cũ (`Electric Motor Temperature`, `synthetic_*_d12_*`, `140` SSE log cũ) theo kế hoạch đã duyệt; cập nhật `scripts/prepare_kaggle.py`, `scripts/run_benchmarks.py`, `scripts/plot_results.py`, `docs/interface_contract.md`, `THIRD_PARTY_NOTICES.md` và bộ test cho SUSY `5M x 18`; sinh lại `7` file `.bin`, `susy_sample.bin` và `2` tập `E08` `d=18`; đo sạch `E05–E16` với `--win-high-priority --p-opt 12`; vẽ lại 11 biểu đồ, cập nhật `tests/test_plot_results.py`, `docs/pcam_design.md` và `AI_USAGE.md`.
- Kết quả: Đo hoàn tất `E05–E16` (`936` dòng thô trong `results/raw/a2_kmeans_runs.csv`, `101` nhóm summary trong `results/summary/a2_summary.csv`, `140` file SSE trong `results/raw/sse/`), vẽ lại `11` PNG trong `results/figures/` và `results/summary/a2_tables.md`, cập nhật `tests/test_plot_results.py` và `docs/pcam_design.md` Mục 3.
- Phần đã sử dụng: `scripts/prepare_kaggle.py`, `scripts/gen_large_synthetic.py`, `scripts/run_benchmarks.py`, `scripts/plot_results.py`, `tests/test_plot_results.py`, `docs/pcam_design.md`.
- Chỉnh sửa của nhóm: Mở rộng `E05, E11, E14` lên `N = 5,000,000, D = 18`, nâng `E08` lên `D = 18` và `E12` quét `D = {4, 8, 12, 18}`; phát hiện lệch xung nhịp giữa hai nhóm bài đo (`FAST/Turbo` vs `SLOW` bị hạ xung), đo lại `E06, E07, E08, E09, E10, E13, E16` và `E15` tách lẻ kèm kiểm tra `% Processor Performance` trong `Legion Performance Mode`, đưa bộ đối chứng `N = 1M, D = 18, K = 32` qua `E07, E10, E12, E13` về đồng nhất (`seq 4,323.9–4,386.8 ms`, `fused12 725.1–756.1 ms`, speedup `5.76x–6.02x`), `E15` quy đổi `20` vòng khớp `E10` (`seq 4,281.6 ms`, `fused12 747.0 ms`, `0/20` cấu hình vượt `1.25x`), `E09 -> E10 -> E11` tuyến tính (`436.9 -> 4,363.3 -> 21,901.1 ms`) và `E05` khớp `E11` trên `5M x 18` (`6.66x` vs `6.75x`); cập nhật kỳ vọng kiểm chứng trong `tests/test_plot_results.py` (`3357.1`, `730.8 MiB`, `E14` `5M x 128` `3.39x`, `E15` chỉ `("kmeanspp", 43)` hội tụ sau `96` vòng).
- Kiểm chứng: `bad_status = 0` trên toàn bộ `936` dòng, `max(rel_sse_diff_seq) = 8.97e-14 < 1e-6`; `CRLF=False` và `git diff --check` sạch; `mingw32-make test` (9/9 PASS), `mingw32-make test_mpi` (`ranks=1,2,4` PASS), `python tests/test_kmeans_cli_and_bench.py -v` (`19/19` PASS) và `python tests/test_plot_results.py -v` (`16/16` PASS).
- Commit/issue liên quan: Nhánh `duong` (SUSY dataset migration & A2 re-benchmark)

## Phần B — Quỳnh Anh (nhánh `quynhanh`)

### QA1
- Thời gian: 2026-12-07
- Người sử dụng: Quỳnh Anh
- Công cụ/mô hình: Antigravity (Google DeepMind)
- Mục đích: Thiết lập nhánh cá nhân `quynhanh`, tải bộ dữ liệu Kaggle vào `data/raw/`, đo thông số máy chuẩn A1 (`T04`), cài đặt toolchain MSYS2 UCRT64 (`g++`, `libgomp`, `mingw32-make`) và cập nhật thông số lên `docs/interface_contract.md` cùng Google Sheet theo dõi.
- Prompt hoặc tóm tắt prompt: Kéo repo và đọc các tài liệu `.md`/Google Sheet kế hoạch; tạo nhánh `quynhanh`; tải bộ dữ liệu *Electric Motor Temperature* về `data/raw/`; đo chi tiết CPU/RAM/OS của máy tính hiện tại; cài MSYS2 UCRT64 (`g++ 16.2.0`, `libgomp 16.2.0-7`, `mingw32-make`) và thêm vào `PATH`; ghi cấu hình máy A1 vào `docs/interface_contract.md` và cập nhật Google Sheet.
- Kết quả: Hoàn thành `T04` cho Máy A1 (`i7-13620H`, 10 lõi/16 luồng, `15.64 GiB` RAM DDR5-5200 single-channel, Windows 11 Build `26100`, `g++ 16.2.0`, `libgomp 16.2.0-7`, `GNU Make 4.4.1`, `Python 3.13.15`); bổ sung mục 8.1 vào `docs/interface_contract.md`.
- Phần đã sử dụng: Quy trình cài đặt MSYS2 UCRT64, lệnh đo phần cứng WMI/CIM trên PowerShell và bảng tóm tắt cấu hình mục 8.1 trong `docs/interface_contract.md`.
- Chỉnh sửa của nhóm: Đối chiếu ngưỡng RAM khả dụng thực tế (`~5.65 GiB` trống lúc đo) để chốt phương án chạy `E03` (`N = 1e8` khi tắt ứng dụng nền, dự phòng `5e7`) và kiểm tra `data/raw/` bị `.gitignore` chặn.
- Kiểm chứng: Biên dịch và chạy thử chương trình C++17 + OpenMP với `-std=c++17 -O3 -march=native -Wall -Wextra -Werror -fopenmp` cho kết quả `_OPENMP=202111`, `max_threads=16`, `sum=16`; xác nhận `git status` sạch, không sót dữ liệu lớn.
- Commit/issue liên quan: `1057940`, `857fc84` (trên nhánh `quynhanh`)

### QA2
- Thời gian: 2026-12-07
- Người sử dụng: Quỳnh Anh
- Công cụ/mô hình: Claude Code (Anthropic)
- Mục đích: Lập kế hoạch Bài A2 và viết các script chuẩn bị dữ liệu độc lập với mã C++ (`scripts/binfmt.py`, `scripts/gen_large_synthetic.py`, `scripts/prepare_kaggle.py`) cùng dữ liệu mẫu `data/sample/`.
- Prompt hoặc tóm tắt prompt: Đọc `docs/interface_contract.md`, `CONTRIBUTIONS.md` và bảng kế hoạch, xác định task A2 của Quỳnh Anh, rồi viết script sinh dữ liệu tổng hợp và tiền xử lý Kaggle đúng mục 2.3 của hợp đồng.
- Kết quả: Ba script Python và hai tệp mẫu tổng hợp 2000×12 (`uniform`, `skewed`), mỗi tệp 192024 byte. Thêm `data/sample/motor_sample.bin` (2000×12, 2000 dòng đầu của dữ liệu Kaggle đã z-score và xáo trộn, seed 42).
- Phần đã sử dụng: Toàn bộ mã script sau khi Quỳnh Anh rà soát; tệp mẫu sinh bằng `gen_large_synthetic.py --n 2000 --d 12 --k 4 --std 0.5 --seed 42` (`--dist uniform` hoặc `skewed`); chạy lại đúng lệnh này cho kết quả trùng từng byte.
- Chỉnh sửa của nhóm: Rà soát PR #7 và chạy `prepare_kaggle.py` trên `data/raw/measures_v2.csv` thật (`N = 1,330,816`, `D = 12`, thoát mã `0`, sinh 6 tệp `.bin` và `electric_motor_stats.json`). Theo nhận xét review, sửa: ghi `.bin` bằng `arr.tofile` (không nhân đôi bộ nhớ), tạo thư mục cha cho `--out`, từ chối `--std inf`, báo gọn khi CSV rỗng hoặc có ô không phải số.
- Kiểm chứng: Đọc lại `.bin` bằng `binfmt.read_bin` (kiểm tra magic, version, kích thước, `isfinite`); xác nhận tính tất định theo seed, tổng kích thước cụm `skewed` bằng `N`; chạy `prepare_kaggle.py` trên CSV giả 3000 dòng. Sau review: các ca biên mới (`--std inf`, `--out` thư mục chưa có, CSV thiếu cột/ô chữ) trả mã lỗi gọn thay vì traceback.
- Commit/issue liên quan: `e142e9a`, `91d7776`, `9d0aec3`, `17cbeac`, `9b76a25` và Pull Request #7 (nhánh `quynhanh`).

### QA3
- Thời gian: 2026-12-07
- Người sử dụng: Quỳnh Anh
- Công cụ/mô hình: Claude Code (Anthropic)
- Mục đích: Viết các biến thể Bài A1 không dùng MPI: `dot_types.hpp`, `dot_common.hpp`, `dot_variants.hpp`, `dot_seq.cpp`, `dot_seq_simd.cpp`, `dot_omp.cpp` (`false_sharing`, `padded`, `reduction`), `main_dot.cpp` và `tests/test_dot.cpp`.
- Prompt hoặc tóm tắt prompt: Sau khi Quỳnh Anh nhận toàn bộ Bài A1, cài đặt theo `docs/interface_contract.md` mục 3.1, 4.1, 5.1, 6.1: sinh vector xác định, tham chiếu Kahan `long double`, băng thông, JSON `A1-Dot`, mã thoát; kiểm thử biên (`N = 0`, `N < threads`, lịch/chunk, `reps`).
- Kết quả: Các tệp trên; `make seq seq_simd omp debug asan` biên dịch sạch với `-Wall -Wextra -Werror`, `bin/test/test_dot` PASS, chạy `dot_cli` trên các target `debug` và `asan` (ASan/UBSan) không báo lỗi.
- Phần đã sử dụng: Toàn bộ mã sau khi Quỳnh Anh rà soát.
- Chỉnh sửa của nhóm: *(Quỳnh Anh bổ sung sau khi rà soát và build lại trên Windows MSYS2 UCRT64 bằng `mingw32-make`.)*
- Kiểm chứng: Build và test trên Linux (g++, libgomp) trong môi trường của Claude; chưa chạy trên máy Windows chuẩn. Phát hiện `rel_error` của tổng tuần tự đạt `~1.3e-11` ở `N = 2e7` và `~4.3e-11` ở `N = 1e8`, vượt ngưỡng `1e-11` của hợp đồng; `dot_cli` chỉ in cảnh báo (xem mô tả PR).
- Commit/issue liên quan: xem Pull Request của nhánh `a1-dot`.

### QA4
- Thời gian: 2026-12-08
- Người sử dụng: Quỳnh Anh
- Công cụ/mô hình: Claude Code (Anthropic)
- Mục đích: Cài đặt `T16`: `init_kmeanspp` tuần tự và song song bước cập nhật `min_dist_sq` (OpenMP, `default(none)`), tổng tiền tố 2 mức để rút mẫu có trọng số, và `init_centroids` nối vào mọi runner K-means.
- Prompt hoặc tóm tắt prompt: Lên plan T16 theo Sheet và `docs/interface_contract.md` mục 5 bước 4; Quỳnh Anh bổ sung 4 yêu cầu (fallback `last_nonzero_b` và `B = min(threads, n)`; `parallel == false` không gọi `omp_*`; chỉ so `==` giữa các schedule và `threads = 1` với tuần tự; kiểm tra tham số trong `init_centroids` và thêm `-fsyntax-only` cho `seq_simd`) rồi triển khai theo TDD.
- Kết quả: `src/kmeans/kmeans_init.cpp` (`init_kmeanspp`, `init_centroids`), `src/kmeans/kmeans_common.hpp` gọi `init_centroids`; test mới trong `tests/test_kmeans_base.cpp` và sửa đoạn KMeansPP trong `tests/test_kmeans.cpp` (trước đây khẳng định phải ném lỗi).
- Phần đã sử dụng: Toàn bộ mã sau khi Quỳnh Anh rà soát.
- Chỉnh sửa của nhóm: *(Quỳnh Anh bổ sung sau khi rà soát.)*
- Kiểm chứng: `mingw32-make test` trên Windows MSYS2 UCRT64 (g++ 16.2) PASS toàn bộ (`test_common`, `test_dot`, `test_kmeans_base`, `test_kmeans`, kể cả bản `_debug`); biên dịch `-fsyntax-only` `kmeans_init.cpp` với cờ `seq`, `seq_simd`, `mpi` (không OpenMP) không cảnh báo. ASan/UBSan chạy trên CI Linux khi push.
- Commit/issue liên quan: `12d10a9`, `659e54f`, `a509866` (nhánh `quynhanh`).

### QA5
- Thời gian: 2026-12-08
- Người sử dụng: Quỳnh Anh
- Công cụ/mô hình: Claude Code (Anthropic)
- Mục đích: Hoàn tất `T17`: hàm `write_sse_log` ghi lịch sử SSE (đã lưu trên RAM trong vòng lặp) ra CSV `--sse-log` sau khi `t_compute_ms` dừng; khóa bằng test hai chế độ `fixed_iter`/`tol`.
- Prompt hoặc tóm tắt prompt: Lên plan T17 theo Sheet và `docs/interface_contract.md` (mục 4 "chống nhiễu I/O", 5.2, 5.3, 6.2); Quỳnh Anh bổ sung yêu cầu (include guard, `binary | trunc`, locale `C`, từ chối NaN/Inf, kiểm tra `flush`/`close`; test dùng tệp tạm duy nhất + RAII, đọc nhị phân kiểm tra không có `\r`, kiểm tra `pos == field.size()`, ca đường dẫn rỗng, 2 test biên `Tol`; ghi thứ tự gọi vào hợp đồng mục 5.2 và mục 7).
- Kết quả: `src/kmeans/sse_log.hpp` (mới), test `test_write_sse_log` và `test_tol_mode_edges` trong `tests/test_kmeans_base.cpp`, cập nhật `docs/interface_contract.md` mục 5.2 và 7. Rà soát xác nhận các runner hiện có đã `reserve(max_iter)` và không có I/O trong vòng Lloyd.
- Phần đã sử dụng: Toàn bộ mã sau khi Quỳnh Anh rà soát.
- Chỉnh sửa của nhóm: *(Quỳnh Anh bổ sung sau khi rà soát.)*
- Kiểm chứng: `mingw32-make test` trên Windows MSYS2 UCRT64 (g++ 16.2) PASS toàn bộ, kể cả bản `_debug`. Lần chạy đầu phát hiện kỳ vọng `changed_points` ở vòng 2 của test biên tính tay sai (thực tế `1`, không phải `2`); đã sửa test, mã không đổi.
- Commit/issue liên quan: xem nhánh `quynhanh` (commit `feat(a2): add post-compute SSE history writer for --sse-log (T17)` và commit tài liệu đi kèm).

### QA6
- Thời gian: 2026-12-08
- Người sử dụng: Quỳnh Anh
- Công cụ/mô hình: Claude Code (Anthropic)
- Mục đích: Cài đặt `T20`: hai biến thể đối chứng tranh chấp `omp_critical` và `omp_atomic` (runner chung `run_kmeans_omp_shared<UseAtomic>` trong `src/kmeans/kmeans_omp.cpp`) và đưa chúng vào bộ test `tests/test_kmeans.cpp`.
- Prompt hoặc tóm tắt prompt: Lên plan T20 theo Sheet, `docs/interface_contract.md` (mục 1, 4, 5, 8) và `docs/pcam_design.md` §2.2; Quỳnh Anh bổ sung: ghi chú kiến trúc inline, chỉ chạy `mingw32-make test` trên Windows (ASan qua CI Linux), rà đủ mọi danh sách biến thể trong test, chạy thí nghiệm xóa `atomic` để chứng minh test bắt lỗi.
- Kết quả: Pha 1 gán cụm song song; Pha 2 mọi luồng cộng thẳng vào một mảng chung `sums[K*D]`, `counts[K]` (`critical` khóa cả điểm, `atomic` khóa từng phần tử), tâm mới qua `detail::finalize_centroids_from_buffers`, SSE trên `c_new`. Ba quyết định thiết kế:
  1. `omp_critical` khóa cả cập nhật một điểm bằng `critical(ttss_kmeans_update)`: tuần tự hóa pha Update có chủ đích, làm đối chứng xấu nhất cho E06/E07 theo PCAM §2.2.
  2. `sums`/`counts` không padding `alignas(64)`: giữ nguyên tranh chấp cache line — chính là hiện tượng E06/E07 cần đo so với `thread_local`/`fused_padded_simd`.
  3. Tạm chép Pha 1 và vòng SSE từ `omp_thread_local` thay vì tách helper chung, để không sửa runner đã test của Dương trong lúc T18/T22 đang làm; sẽ gộp helper sau T22.
- Phần đã sử dụng: Toàn bộ mã sau khi Quỳnh Anh rà soát.
- Chỉnh sửa của nhóm: *(Quỳnh Anh bổ sung sau khi rà soát.)*
- Kiểm chứng: `mingw32-make test` trên Windows MSYS2 UCRT64 (g++ 16.2) PASS toàn bộ, kể cả bản `_debug`. Hai biến thể được thêm vào 6 cấu hình `verify_runner_contract` (p = 1, 4, 8) và 10 danh sách biến thể trong `tests/test_kmeans.cpp`; `p = 1` khớp `seq` (`labels ==`, SSE sai số `1e-11`), `p > 1` sai số SSE `< 1e-6`. Test mới `test_shared_accum_contention` (`x_i = i`, `N = 20000`, 8 luồng, `K = 1` và `K = 2` lệch) so tâm bằng đúng trung bình. Thí nghiệm: tạm xóa `#pragma omp atomic update` trước `counts[cid]` → 3/3 lần chạy test FAIL (6 assert của `test_shared_accum_contention` cùng các test so sánh với `seq`), khôi phục lại thì PASS; bản bị xóa không được commit. ASan/UBSan chạy trên CI Linux khi push.
- Commit/issue liên quan: `2d135a6`, `5cc602a` (nhánh `quynhanh`).

### QA7
- Thời gian: 2026-12-10
- Người sử dụng: Quỳnh Anh
- Công cụ/mô hình: Claude Code (Anthropic)
- Mục đích: Cài đặt `T27`: `scripts/plot_results.py` sinh toàn bộ biểu đồ và bảng A2 (`E05–E16`, gồm Peak RSS) từ CSV đo thật.
- Prompt hoặc tóm tắt prompt: Lên plan T27 theo Sheet và `docs/interface_contract.md` (mục 6.2, 8); Quỳnh Anh bổ sung 6 yêu cầu (cột chồng E06/E07 chỉ gồm `t_assign` + `t_update`; ghi file LF, đường dẫn neo theo repo, thêm bảng E08/E16; lọc chặt E15 và hiển thị `converged`; speedup E14 tính từ `t_init`; helper sweep không ép đủ biến thể, `errorbar` dùng delta; đối chiếu summary với raw hai chiều) rồi triển khai theo TDD.
- Kết quả: `scripts/plot_results.py`, `tests/test_plot_results.py`, 11 hình `results/figures/a2_*.png`, bảng `results/summary/a2_tables.md`, hướng dẫn chạy trong `README.md`. Script dừng nếu summary không khớp dữ liệu thô.
- Phần đã sử dụng: Mã, hình và bảng nêu trên.
- Chỉnh sửa của nhóm: *(Quỳnh Anh bổ sung sau khi rà soát.)*
- Kiểm chứng: `python tests/test_plot_results.py` và `python scripts/plot_results.py` chạy trên Windows (Python 3, matplotlib 3.11.2); mở từng hình kiểm tra bố cục; các tệp văn bản không có `\r`. Test này không chạy trong CI vì CI không cài `matplotlib`. Không đo lại benchmark và không sửa dữ liệu trong `results/raw/`.
- Commit/issue liên quan: nhánh `quynhanh` (các commit `(T27)`).

## Tuyên bố
Nhóm chịu trách nhiệm về tính đúng đắn, bản quyền, số liệu thực nghiệm và mọi nội dung đã nộp.
