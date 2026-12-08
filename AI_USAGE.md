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
- Mục đích: Thiết kế quy trình PCAM định hướng, lập kế hoạch thực nghiệm OFAT, phản biện cấu trúc dự án/Makefile/Git và dựng khung thư mục ban đầu (`T01`).
- Prompt hoặc tóm tắt prompt: Thảo luận phương án thiết kế PCAM cho bài A1 (tích vô hướng) và A2 Chủ đề 6 (K-means song song); phản biện tính hợp lệ của bảng theo dõi tiến độ, cấu trúc thư mục, cờ biên dịch và quy trình nhánh Git; dựng bộ tệp khung ban đầu.
- Kết quả: Chốt kế hoạch thực nghiệm OFAT, bảng theo dõi Google Sheet 1 tab, và khung thư mục ban đầu (`.gitignore`, `.gitattributes`, `README.md`, `THIRD_PARTY_NOTICES.md`, `AI_USAGE.md`, `CONTRIBUTIONS.md`, `requirements.txt`).
- Phần đã sử dụng: Cấu trúc thư mục và các tệp cấu hình/tài liệu khung ban đầu của `T01`.
- Chỉnh sửa của nhóm: Điều chỉnh lịch thực tế từ 02/12 đến 25/12, đổi tiêu đề sang bài tập lớn, tách nhánh `duong` và `quynhanh` làm việc qua Merge Commit, tiếp tục thảo luận chốt bộ dữ liệu cho A2 trước khi viết `T02`.
- Kiểm chứng: Rà soát thủ công cây thư mục, kiểm tra các mẫu loại trừ trong `.gitignore` (chặn dữ liệu lớn, `kaggle.json`, `.env*`, PDF tham khảo ở thư mục gốc nhưng giữ `data/sample/*.bin`).
- Commit/issue liên quan: `025cf37`

### D2
- Thời gian: 2026-12-06
- Người sử dụng: Dương
- Công cụ/mô hình: Antigravity (Google DeepMind)
- Mục đích: Chuẩn hóa quy trình commit, quy chuẩn biên dịch C++17/OpenMP và mẫu mô tả Pull Request trên GitHub.
- Prompt hoặc tóm tắt prompt: Tạo tệp `CONTRIBUTING.md` và mẫu mô tả Pull Request phù hợp với dự án C++17 + OpenMP (loại bỏ các quy tắc nội bộ không cần thiết), cập nhật lại phân công cùng viết Báo cáo và làm Slide cho cả hai thành viên.
- Kết quả: Tạo `CONTRIBUTING.md`, `.github/pull_request_template.md`, và cập nhật `CONTRIBUTIONS.md`, `AI_USAGE.md`.
- Phần đã sử dụng: Toàn bộ mẫu `CONTRIBUTING.md` và `.github/pull_request_template.md` sau khi đối chiếu với yêu cầu B.1/B.2.
- Chỉnh sửa của nhóm: Bỏ các thuật ngữ nội bộ khỏi quy chuẩn nhóm, giữ phần làm Báo cáo và Slide là công việc chung của cả Dương và Quỳnh Anh.
- Kiểm chứng: Kiểm tra lại `git status`, xác nhận nội dung checklist khớp với cấu trúc C++17/OpenMP (`default(none)`, không `-ffast-math`, `make test`, `make asan`).
- Commit/issue liên quan: `e92dca7` (và PR/commit cập nhật `AI_USAGE.md`, `CONTRIBUTIONS.md`)

### D3
- Thời gian: 2026-12-07
- Người sử dụng: Dương
- Công cụ/mô hình: Antigravity (Google DeepMind)
- Mục đích: Đồng bộ môi trường Windows 11 MSYS2 UCRT64, chặn thư mục `tai_lieu_tham_khao/` khỏi Git và soạn thảo hợp đồng giao diện hệ thống `docs/interface_contract.md` (`T02`).
- Prompt hoặc tóm tắt prompt: Cập nhật cấu hình máy chuẩn, thêm `tai_lieu_tham_khao/` vào `.gitignore`, sửa chú thích `.gitattributes`, rồi thiết kế và phản biện chéo `docs/interface_contract.md` (header `.bin` 24 byte, `DotConfig/Result`, `KMeansConfig/Result`, CLI, lược đồ JSON/CSV và bảng ánh xạ `E01–E15`).
- Kết quả: Hoàn thiện `docs/interface_contract.md`, cập nhật `.gitignore` và `.gitattributes`.
- Phần đã sử dụng: Bố cục đặc tả `docs/interface_contract.md` và các quy tắc chặn/chuẩn hóa dòng cuối trong `.gitignore`, `.gitattributes`.
- Chỉnh sửa của nhóm: Rà soát phản biện chéo bổ sung 20 điểm kiểm soát biên (lọc `!std::isfinite`, cắt lát `limit_n/limit_d`, `ddof=0` cho Z-score, phân tách `t_assign/t_update` 2 pha cho `critical/atomic`, đánh giá SSE trên `c_new`, quy ước `TIMEOUT` 120s cho `E07` và chống trùng tệp SSE).
- Kiểm chứng: Biên dịch kiểm tra cú pháp các `struct` và `static_assert` trong hợp đồng (`BinHeader == 24` byte, `DotConfig/Result`, `KMeansConfig/Result`) bằng `g++ -std=c++17 -O3 -Wall -Wextra -Werror -fsyntax-only` đạt `exit code 0`; kiểm tra `git status` xác nhận `tai_lieu_tham_khao/` bị bỏ qua.
- Commit/issue liên quan: `5b61941`, `b7f0e9c`, `394c383` và PR/commit gộp `docs/interface_contract.md` (`T02`)

### D4
- Thời gian: 2026-12-07
- Người sử dụng: Dương
- Công cụ/mô hình: Antigravity (Google DeepMind)
- Mục đích: Mở rộng hợp đồng giao diện (`docs/interface_contract.md`) và bảng theo dõi/mục lục Google Sheet cho gói đối chiếu MPI tinh gọn (`dot_mpi`, `kmeans_mpi`), đồng thời cài đặt và kiểm chứng biên dịch/chạy thử MS-MPI trên Windows 11 (MSYS2 UCRT64).
- Prompt hoặc tóm tắt prompt: Bổ sung đặc tả gói MPI tinh gọn đối chiếu OpenMP vs MPI cho Bài A1 (`dot_mpi` dùng `MPI_Reduce`) và Bài A2 (`kmeans_mpi` dùng `MPI_Bcast` + `MPI_Allreduce` đo tách `t_comm_ms`) tại cấu hình neo `N=1e6, D=12, K=32` và mốc `K=128`.
- Kết quả: Cập nhật `docs/interface_contract.md` (target `mpi`/`test_mpi`, `DotVariant::Mpi`, `KMeansVariant::Mpi`, `t_comm_ms`, tổng Peak RSS của `p` tiến trình, ánh xạ `E17`/`E18`), đồng bộ Google Sheet (`T38–T40`, `E17–E18`, mục `4.6`).
- Phần đã sử dụng: Đặc tả mở rộng giao diện MPI và lược đồ JSON/CSV cập nhật trong `docs/interface_contract.md`.
- Chỉnh sửa của nhóm: Giới hạn gói MPI đúng 2 thí nghiệm đối chiếu trọng tâm (`E17`, `E18`), tách target biên dịch `mpi` không liên kết `-fopenmp`, giữ nguyên hạn nộp `21/12/2026` và tỷ lệ phân công.
- Kiểm chứng: Kiểm tra cú pháp cấu trúc dữ liệu hợp đồng bằng `g++ -std=c++17 -O3 -Wall -Wextra -Werror -fsyntax-only` (`exit code 0`); biên dịch và chạy thử các hàm tập thể MS-MPI (`MPI_Bcast`, `MPI_Scatterv`, `MPI_Allreduce` với `MPI_UINT64_T`, `MPI_Reduce`) bằng `mpiexec.exe -n 4` đạt `exit code 0`.
- Commit/issue liên quan: `ebeb1bb` (`218af1b` trên `main`)

### D5
- Thời gian: 2026-12-07
- Người sử dụng: Dương
- Công cụ/mô hình: Antigravity (Google DeepMind)
- Mục đích: Đồng bộ hoàn toàn `CONTRIBUTIONS.md`, `README.md` và rubric `R09`/`R12` trên Google Sheet với `docs/interface_contract.md` và bảng WBS/OFAT sau khi đối chiếu chéo toàn repo.
- Prompt hoặc tóm tắt prompt: Khớp phân công `omp_fused_padded_simd` (`T21`) & OFAT A2 cho Dương, A1 + dữ liệu + `plot_results.py` cho Quỳnh Anh; thống nhất `scripts/run_benchmarks.py`, cập nhật hạn `21/12/2026`, giữ tỷ lệ dự kiến `50% / 50%` trong `CONTRIBUTIONS.md`, bổ sung máy A1 (`i7-13620H`) và nhánh MPI trong `README.md`.
- Kết quả: Cập nhật `CONTRIBUTIONS.md`, `README.md` và `R09`/`R12` trên `KeHoach_TheoDoi`.
- Phần đã sử dụng: Nội dung đồng bộ các đầu mục phân công, cấu hình 2 máy chuẩn và đường dẫn script `scripts/run_benchmarks.py`.
- Chỉnh sửa của nhóm: Giữ nguyên tỷ lệ `50% / 50%` ở `CONTRIBUTIONS.md`, cập nhật chính xác GitHub ID `hoquynhanh060705-netizen`, và loại bỏ hoàn toàn dấu vết cũ (`run_benchmarks.sh`, `24/12/2026`).
- Kiểm chứng: Quét đối chiếu chuỗi cũ trên toàn repo (`CONTRIBUTIONS.md`, `README.md`, `docs/`, `.github/`) không còn `run_benchmarks.sh`, `24/12`, `[Cập nhật GitHub ID]`; kiểm tra Google Sheet không còn `run_benchmarks.sh`.
- Commit/issue liên quan: `d1b9f5c` (`8fef531` trên `main`)

### D6
- Thời gian: 2026-12-07
- Người sử dụng: Dương
- Công cụ/mô hình: Antigravity (Google DeepMind)
- Mục đích: Xử lý xung đột khi ghép nhánh `origin/quynhanh` (`1057940`, `857fc84`) vào `main`, tách cấu trúc `AI_USAGE.md` thành hai vùng riêng (`D*` cho Dương, `QA*` cho Quỳnh Anh) và cập nhật quy ước trong `docs/contributing_guide.md` cùng mẫu PR.
- Prompt hoặc tóm tắt prompt: Tách riêng nhật ký AI thành `D1..` và `QA1..` để tránh trùng số thứ tự giữa hai nhánh song song; ghép mục `8.1` cấu hình máy chuẩn từ `origin/quynhanh` vào `docs/interface_contract.md` và đồng bộ mã trên Google Sheet.
- Kết quả: Hoàn tất merge nhánh `origin/quynhanh` vào `main`, chuẩn hóa `AI_USAGE.md`, cập nhật `docs/interface_contract.md` (§8.1), `docs/contributing_guide.md` và `.github/pull_request_template.md`.
- Phần đã sử dụng: Cấu trúc phân tách `Phần A (D*)` / `Phần B (QA*)` và ghép nội dung §8.1 từ nhánh `quynhanh`.
- Chỉnh sửa của nhóm: Giữ nguyên toàn bộ nội dung gốc các mục của hai thành viên, chỉ chuyển mã định danh sang `D1..D6` / `QA1` và bổ sung thông tin MS-MPI vào bảng `8.1`.
- Kiểm chứng: Kiểm tra không còn dấu vết xung đột Git (`<<<<<<<`, `=======`, `>>>>>>>`) trên toàn bộ tệp đã merge; đọc kiểm Google Sheet (`B20 = 0`, đủ log B.1/B.2).
- Commit/issue liên quan: Merge Commit nhánh `origin/quynhanh` vào `main` (`T08`)

### D7
- Thời gian: 2026-12-07
- Người sử dụng: Dương
- Công cụ/mô hình: Antigravity (Google DeepMind)
- Mục đích: Triển khai `Makefile` và thư viện dùng chung `src/common/` (`bin_io.hpp`, `timer.hpp`, `memory.hpp`, `cli.hpp`) kèm bộ kiểm thử đơn vị và hợp đồng cho `T03`.
- Prompt hoặc tóm tắt prompt: Hiện thực hóa `T03` đúng đặc tả `docs/interface_contract.md` (§1–§5) và `docs/contributing_guide.md`: tách 6 target biên dịch (`seq`, `seq_simd`, `omp`, `mpi`, `debug`, `asan`) + `test` / `test_mpi`, kiểm tra 24-byte `BinHeader`, cắt lát `limit_n/limit_d` + lọc `NaN`/`Inf`, bộ đếm `steady_clock`, `Peak RSS` (`GetProcessMemoryInfo` / `VmHWM`), bộ phân tích CLI chuẩn exit code `0/1/2/3`, sau đó review 5 trục và vá 2 lỗi nhỏ trong `cli.hpp`.
- Kết quả: Tạo `Makefile`, `src/common/{bin_io,timer,memory,cli}.hpp`, `tests/test_common.cpp` và `tests/test_common_mpi.cpp` đều ở định dạng LF (`CR = 0`).
- Phần đã sử dụng: Khung `Makefile` đa target Windows/Linux, mã cài đặt `src/common/` và bộ test tương ứng.
- Chỉnh sửa của nhóm: Bổ sung kiểm tra `errno == ERANGE` (bắt underflow `--tol 1e-400` theo chuẩn Red->Green TDD), reset `opts.schedule = OmpScheduleKind::Static` ở nhánh `BuildTarget::Mpi` trong `cli.hpp`, và thêm ca kiểm thử tương ứng trong `tests/test_common.cpp` và `tests/test_common_mpi.cpp`.
- Kiểm chứng: Chạy trực tiếp trên Windows 11 MSYS2 UCRT64 (`-std=c++17 -Wall -Wextra -Werror`, không `-ffast-math`) qua sạch `mingw32-make seq seq_simd omp mpi debug`, `mingw32-make test` (`[PASS]` trên `seq`, `seq_simd`, `omp`, `debug`), `mingw32-make test_mpi` (`[PASS]` ở `ranks=2` và `ranks=4`), và `mingw32-make -n asan`.
- Commit/issue liên quan: Commit & merge `T03` trên nhánh `duong` vào `main`

### D8
- Thời gian: 2026-12-07
- Người sử dụng: Dương
- Công cụ/mô hình: Antigravity (Google DeepMind)
- Mục đích: Hoàn thiện thiết kế PCAM trọng tâm Bài A2 (`docs/pcam_design.md`, `T07`) và triển khai phần lõi tuần tự + vector hóa + khởi tạo Forgy của A2 (`T15`).
- Prompt hoặc tóm tắt prompt: Lập `docs/pcam_design.md` đủ 4 pha P-C-A-M (chú trọng nguyên lý song song hóa, tranh chấp `atomic`/`critical`/thread-local, phạm vi biến dùng chung/riêng và tiêu chí dừng K-means) theo định hướng làm A2 trước cho buổi thuyết trình 21/12; triển khai `src/kmeans/` (`kmeans_types.hpp`, `kmeans_variants.hpp`, `kmeans_common.hpp`, `kmeans_init.cpp`, `kmeans_seq.cpp`, `kmeans_seq_simd.cpp`), mở rộng `Makefile` thêm `test_kmeans_base` và viết `tests/test_kmeans_base.cpp`, rồi rà soát 5 trục và vá các điểm kiểm thử theo TDD.
- Kết quả: Tạo `docs/pcam_design.md` (`124` dòng LF), 6 tệp nguồn `src/kmeans/` (`kmeans_types.hpp`, `kmeans_variants.hpp`, `kmeans_common.hpp`, `kmeans_init.cpp`, `kmeans_seq.cpp`, `kmeans_seq_simd.cpp`), `tests/test_kmeans_base.cpp` và cập nhật `Makefile` (toàn bộ LF, `CR = 0`).
- Phần đã sử dụng: Tài liệu PCAM A2 (`docs/pcam_design.md`), kiến trúc dữ liệu & hợp đồng biến thể A2 (`kmeans_types.hpp`, `kmeans_variants.hpp`), thuật toán lấy mẫu Floyd $O(K)$ không lặp (`init_forgy`), cặp kernel `run_kmeans_seq` (`-fno-tree-vectorize`) và `run_kmeans_seq_simd` (`-O3 -march=native -fopenmp-simd`) cùng bộ kiểm thử `test_kmeans_base`.
- Chỉnh sửa của nhóm: Sau rà soát 5 trục, thay phép nhân nghịch đảo `* (1.0 / cnt)` bằng phép chia IEEE 754 trực tiếp `sums[...] / static_cast<double>(cnt)` trong `finalize_centroids_from_buffers`, kiểm tra `initial_centroids`/`InitMethod` trước khi cấp phát `labels`, và bổ sung test cho nhánh dừng `tol` khi vẫn còn điểm đổi cụm (`changed_points > 0`), biên `N = 1, D = 1, K = 1`, chặn `InitMethod::KMeansPP` khi chưa truyền tâm, cũng như đối chiếu 3 bộ mẫu PR #7 (`data/sample/*.bin`).
- Kiểm chứng: `mingw32-make clean && mingw32-make seq seq_simd omp mpi debug && mingw32-make test && mingw32-make test_mpi` trên Windows 11 MSYS2 UCRT64 (`-std=c++17 -Wall -Wextra -Werror`, không `-ffast-math`) đều PASS (`test_common` trên 4 target, `test_kmeans_base` ở cả `-O3` tách cờ lẫn `_GLIBCXX_DEBUG`, và `test_common_mpi` ở `ranks=2, 4`).
- Commit/issue liên quan: Commit & merge `T07` và `T15` trên nhánh `duong` vào `main`

### D9
- Thời gian: 2026-12-07
- Người sử dụng: Dương
- Công cụ/mô hình: Antigravity (Google DeepMind)
- Mục đích: Đồng bộ `CONTRIBUTIONS.md` và bảng tóm tắt Mục 9 trên Google Sheet khớp với phần điều chỉnh phân công `T09` (`dot_seq`, `dot_seq_simd`) Quỳnh Anh vừa cập nhật trên `KeHoach_TheoDoi`.
- Prompt hoặc tóm tắt prompt: Đối chiếu trực tiếp từng đầu mục `T09–T14`, `T38`, `E01–E04`, `E17` trên `KeHoach_TheoDoi`, giữ nguyên các phần Quỳnh Anh không chuyển (`T10`, `T12` vẫn của Dương) và cập nhật khớp `CONTRIBUTIONS.md` cùng mô tả Mục 9 trên Sheet.
- Kết quả: Chuyển `dot_seq`, `dot_seq_simd` từ hàng của Dương sang hàng của Quỳnh Anh trong `CONTRIBUTIONS.md` và cập nhật `KeHoach_TheoDoi!I137:I138`.
- Phần đã sử dụng: Đối chiếu diff phân công giữa Google Sheet `KeHoach_TheoDoi` và `CONTRIBUTIONS.md`.
- Chỉnh sửa của nhóm: Giữ nguyên toàn bộ tỷ lệ dự kiến (`50% / 50%`) và giữ nguyên các đầu việc khác (`T10`, `T12` của Dương; `T11`, `T13`, `T14`, `T38` của Quỳnh Anh) đúng theo bảng WBS hiện hành trên Sheet.
- Kiểm chứng: Đọc lại trực tiếp `KeHoach_TheoDoi!A136:I140` và kiểm tra dòng `CONTRIBUTIONS.md` khớp hoàn toàn từng tên tệp/hàm với WBS (`T09..T14`, `T38`).
- Commit/issue liên quan: Commit đồng bộ `CONTRIBUTIONS.md` trên nhánh `duong` và merge vào `main`

### D10
- Thời gian: 2026-12-07
- Người sử dụng: Dương
- Công cụ/mô hình: Antigravity (Google DeepMind)
- Mục đích: Triển khai biến thể `kmeans_omp_thread_local` (`T19`), bộ kiểm thử tích hợp/biên Bài A2 `tests/test_kmeans.cpp` (`T18`), và bổ sung target `test_*_asan` cùng GitHub Actions CI chạy `ASan`/`UBSan` trên Linux.
- Prompt hoặc tóm tắt prompt: Hiện thực hóa `src/kmeans/kmeans_omp.cpp` (`OmpThreadLocal` 2 pha với `default(none)`, `schedule(runtime)`, bộ đệm căn lề 64 byte theo luồng, bọc `#ifdef _OPENMP`), xây dựng `tests/test_kmeans.cpp` kiểm định `T15` + `T19`, review 5 trục + phản biện đối kháng, và dựng `.github/workflows/ci.yml` + `Makefile` (`test_kmeans_debug`, `test_asan`) để chạy ASan/UBSan trên `ubuntu-latest`.
- Kết quả: Tạo `src/kmeans/kmeans_omp.cpp` (`T19`), `tests/test_kmeans.cpp` (`T18`), `.github/workflows/ci.yml`, và cập nhật `Makefile` (`test_kmeans_debug`, `test_*_asan`, `test_asan`) + `.gitattributes` (`*.yml`/`*.yaml` `eol=lf`).
- Phần đã sử dụng: Khung 2 pha `t_assign_ms` / `t_update_ms` của `run_kmeans_omp_thread_local` (`Aligned64Allocator` bội số 64 byte), bộ test `tests/test_kmeans.cpp` cùng workflow CI `ubuntu-latest` (`seq`, `seq_simd`, `omp`, `mpi`, `debug`, `asan`, `test`, `test_asan`, `test_mpi`).
- Chỉnh sửa của nhóm: Rà soát thay bộ đệm `std::vector` lồng nhau bằng bộ đệm phẳng liên tục căn lề 64 byte (`Aligned64Allocator` + bước 8 phần tử) tránh cả chia sẻ dòng cache lẫn UB con trỏ đối tượng con dưới UBSan, giới hạn số bộ đệm theo `omp_get_thread_limit()`, bảo toàn bất biến `t_compute_ms >= t_assign_ms + t_update_ms + t_comm_ms`, bổ sung oracle kiểm tra độc lập tâm/nhãn/SSE và ca `InitMethod::KMeansPP`, gắn `test_kmeans_debug` + `test_asan` vào `Makefile`, lọc phần mở rộng văn bản ở bước kiểm tra LF của `ci.yml` để không quét nhầm file nhị phân trong `docs/`/`__pycache__`, và giữ `cancel-in-progress` chỉ cho nhánh phụ.
- Kiểm chứng: Chạy sạch trên Windows 11 MSYS2 UCRT64 (`-std=c++17 -Wall -Wextra -Werror`, không `-ffast-math`): `mingw32-make clean`, `mingw32-make seq seq_simd omp mpi debug`, `mingw32-make test` (`9/9` binary gồm `test_kmeans` và `test_kmeans_debug` đều `[PASS]`), `mingw32-make test_mpi` (`[PASS] ranks=2, 4`), `mingw32-make -n asan` & `mingw32-make -n test_asan` (`exit 0`), kiểm tra `CR = 0` trên toàn bộ tệp tạo/sửa; riêng `make test_asan` chờ chạy thực tế trên GitHub Actions `ubuntu-latest` khi push.
- Commit/issue liên quan: Nhánh `duong` (`T18`, `T19`, CI `ASan`/`UBSan`)

### D11
- Thời gian: 2026-12-07
- Người sử dụng: Dương
- Công cụ/mô hình: Antigravity (Google DeepMind)
- Mục đích: Triển khai biến thể tối ưu 1 lượt đọc `kmeans_omp_fused_padded_simd` (`T21`) trong `src/kmeans/kmeans_omp.cpp` và mở rộng `tests/test_kmeans.cpp` kiểm định đầy đủ biến thể mới.
- Prompt hoặc tóm tắt prompt: Hiện thực hóa `run_kmeans_omp_fused_padded_simd` hợp nhất Pha 1 (gán cụm + tích lũy cục bộ căn lề 64 byte kết hợp `#pragma omp simd`) trong 1 lần duyệt DRAM, nối Pha 2 gộp bộ đệm luồng và tính SSE trên `c_new`, rà soát 5 trục với `code-reviewer` và kiểm chứng toàn bộ target Windows.
- Kết quả: Cập nhật `src/kmeans/kmeans_omp.cpp` (`T21`), `tests/test_kmeans.cpp` (chạy đầy đủ ma trận ca biên, lịch và 3 tệp mẫu cho `OmpFusedPaddedSimd`) và `AI_USAGE.md` (`D11`).
- Phần đã sử dụng: Kiến trúc `ThreadLocalScratch` dùng chung (`Aligned64Allocator` bước 64 byte), hàm gộp cụm `merge_single_cluster`, vùng song song 1-pass `run_kmeans_omp_fused_padded_simd` với `default(none)` + `schedule(runtime)` + `#pragma omp simd` và bộ kiểm thử `tests/test_kmeans.cpp`.
- Chỉnh sửa của nhóm: Sau rà soát 5 trục, tách `ThreadLocalScratch` và `merge_single_cluster` để tránh trùng lặp giữa `OmpThreadLocal` và `OmpFusedPaddedSimd`, lưu `phase1_threads` từ Pha 1 truyền sang Pha 2 tránh lệch team size giữa hai vùng `omp parallel`, bổ sung vòng lặp kiểm tra tham số rỗng/`NaN`/`Inf` đối xứng cho `OmpFusedPaddedSimd`, và rà sạch ghi chú mang dấu vết ID tạm trong mã nguồn.
- Kiểm chứng: Chạy sạch trên Windows 11 MSYS2 UCRT64 (`-std=c++17 -Wall -Wextra -Werror`, không `-ffast-math`): `mingw32-make clean`, `mingw32-make seq seq_simd omp mpi debug`, `mingw32-make test` (`9/9` binary gồm `test_kmeans` và `test_kmeans_debug` đều `[PASS]`), `mingw32-make test_mpi` (`[PASS] ranks=2, 4`), kiểm tra `OMP_THREAD_LIMIT={1,2}` và `OMP_DYNAMIC=TRUE`/`OMP_NUM_THREADS=1`/`OMP_SCHEDULE=dynamic,1`, biên dịch cú pháp `kmeans_omp.cpp` với `-DTARGET_SEQ`/`-DTARGET_SEQ_SIMD`/`-DTARGET_MPI` thoát mã `0`, và kiểm tra `CR = 0` trên toàn bộ tệp sửa.
- Commit/issue liên quan: Nhánh `duong` (`T21`)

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

## Tuyên bố
Nhóm chịu trách nhiệm về tính đúng đắn, bản quyền, số liệu thực nghiệm và mọi nội dung đã nộp.
