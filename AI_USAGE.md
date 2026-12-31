# Nhật ký sử dụng AI (AI Usage Log)

Ghi nhận việc dùng công cụ AI trong bài tập lớn theo yêu cầu minh bạch học thuật (Mục B.2). Mỗi mục gắn với commit hoặc Pull Request tương ứng.

## Phạm vi sử dụng AI
- Vai trò: tăng tốc các việc lặp lại (khung cấu hình, boilerplate, test biên) và nâng chất lượng (phản biện thiết kế, tìm lỗi sớm, giải thích lỗi biên dịch/sanitizer, rà soát tài liệu). Nhóm giữ quyền quyết định kỹ thuật, tự kiểm chứng và chịu trách nhiệm toàn bộ bài nộp.
- Quy trình: nhóm xác định bài toán và phương án, nhờ AI phản biện rủi ro hoặc gợi ý hướng làm nhanh hơn, nhóm chốt lựa chọn cuối cùng rồi mới dùng AI hỗ trợ viết nháp/rà soát.
- Các mảng dùng AI: tìm ý tưởng; giải đáp thuật toán (PCAM, OpenMP, false sharing, MPI); dựng khung thư mục và cấu hình; hỗ trợ lập trình, gỡ lỗi và phát hiện lỗi; xử lý dữ liệu; phản biện test và kế hoạch đo; chỉnh ngữ pháp và gợi ý tài liệu tham khảo.
- Phần nhóm làm chủ: chốt kiến trúc và thông số đo; rà soát, chỉnh sửa mọi phần có AI hỗ trợ; chạy `mingw32-make test`, `mingw32-make debug`; đo số liệu thật trên Windows (MSYS2 UCRT64); viết Báo cáo và Slide.
- Giới hạn: không giao làm trọn gói không qua rà soát; không tạo số liệu, log, biểu đồ giả; không giấu việc dùng AI; không đưa `kaggle.json`, `.env*` hoặc thông tin cá nhân lên dịch vụ công cộng.

## Lịch sử

Để tránh trùng số khi mở PR song song, nhật ký tách thành `D1, D2, ...` (Dương, nhánh `duong`) và `QA1, QA2, ...` (Quỳnh Anh, nhánh `quynhanh`).

## Phần A: Dương (nhánh `duong`)

### D1
- Thời gian: 2026-20-11 đến 2026-12-04
- Người sử dụng: Dương
- Công cụ/mô hình: Antigravity (Google DeepMind) + mô hình ngoài phản biện chéo
- Mục đích: Phản biện thiết kế PCAM/OFAT và dựng khung repo ban đầu.
- Prompt hoặc tóm tắt prompt: Đưa phương án PCAM và cấu trúc repo(đã được lập từ trước) để phản biện, sau đó gợi tạo 7 tệp khung.
- Kết quả: Chốt kế hoạch OFAT, Sheet theo dõi và 7 tệp khung (`.gitignore`, `.gitattributes`, `README.md`, `THIRD_PARTY_NOTICES.md`, `AI_USAGE.md`, `CONTRIBUTIONS.md`, `requirements.txt`).
- Phần đã sử dụng: Bố cục thư mục và bản nháp cấu hình ban đầu.
- Chỉnh sửa của nhóm:tách nhánh qua Merge Commit và chốt dữ liệu đo bài K- Means.
- Kiểm chứng: Rà cây thư mục và `.gitignore` (chặn dữ liệu lớn, `kaggle.json`, `.env*`, PDF; giữ `data/sample/*.bin`).
- Commit/issue liên quan: `025cf37`

### D2
- Thời gian: 2026-12-06
- Người sử dụng: Dương
- Công cụ/mô hình: Antigravity (Google DeepMind)
- Mục đích: Dựng nhanh hướng dẫn đóng góp và mẫu PR .
- Prompt hoặc tóm tắt prompt: Soạn mẫu PR.
- Kết quả: Tạo `CONTRIBUTING.md`, `.github/pull_request_template.md`; cập nhật `CONTRIBUTIONS.md`, `AI_USAGE.md`.
- Phần đã sử dụng: Khung checklist và bố cục hai tệp quy trình.
- Chỉnh sửa của nhóm: Giữ Báo cáo và Slide là việc chung.
- Kiểm chứng: `git status`, khớp checklist (`default(none)`, không `-ffast-math`, `make test`, `make asan`).
- Commit/issue liên quan: `e92dca7`

### D3
- Thời gian: 2026-12-07
- Người sử dụng: Dương
- Công cụ/mô hình: Antigravity (Google DeepMind)
- Mục đích: Cập nhật đặc tả và Sheet theo dõi công việc thành viên.
- Prompt hoặc tóm tắt prompt: Hỏi đáp về yêu cầu MPI (`MPI_Reduce`, `MPI_Bcast`, `MPI_Allreduce`, `t_comm_ms`) và cập nhật tài liệu.
- Kết quả: Cập nhật `docs/interface_contract.md` và Sheet theo dõi.
- Phần đã sử dụng: Bản cập nhật đặc tả MPI và lược đồ JSON/CSV.
- Chỉnh sửa của nhóm: Cập nhật các phép đo cho MPI.
- Kiểm chứng: `g++ -fsyntax-only` exit `0`; `mpiexec.exe -n 4` thử các phép tập thể MPI trên Windows exit `0`.
- Commit/issue liên quan: `ebeb1bb` (`218af1b` trên `main`)


### D4
- Thời gian: 2026-12-07
- Người sử dụng: Dương
- Công cụ/mô hình: Antigravity (Google DeepMind)
- Mục đích: Gỡ xung đột merge `origin/quynhanh` vào `main` và tách mã nhật ký `D*`/`QA*`.
- Prompt hoặc tóm tắt prompt: Nhờ giải thích các đoạn xung đột (`1057940`, `857fc84`) để chọn cách gộp an toàn.
- Kết quả: Merge xong vào `main`; cập nhật `AI_USAGE.md`, `docs/interface_contract.md`, `docs/contributing_guide.md` và mẫu PR.
- Phần đã sử dụng: Gợi ý gỡ xung đột và cách tách mã nhật ký theo thành viên.
- Chỉnh sửa của nhóm: Giữ nguyên nội dung gốc, chỉ đổi mã và thêm thông tin MS-MPI vào mục cấu hình máy.
- Kiểm chứng: Không còn conflict marker Git; Sheet đủ log B.1/B.2.
- Commit/issue liên quan: Merge `origin/quynhanh` vào `main`

### D5
- Thời gian: 2026-12-07
- Người sử dụng: Dương
- Công cụ/mô hình: Antigravity (Google DeepMind)
- Mục đích: Hướng dẫn về cách dựng `Makefile`, thư viện dùng chung `src/common/` và unit test.
- Prompt hoặc tóm tắt prompt: Thảo luận và phản biện 6 target và giao diện `bin_io`, `timer`, `memory`, `cli`.
- Kết quả: `Makefile`, `src/common/{bin_io,timer,memory,cli}.hpp`, `tests/test_common.cpp`, `tests/test_common_mpi.cpp` (LF).
- Phần đã sử dụng: Khung `Makefile`, bộ header `src/common/` và 2 bộ test.
- Chỉnh sửa của nhóm: Bắt underflow `--tol 1e-400` bằng `errno == ERANGE`, reset `schedule` ở nhánh MPI và thêm test.
- Kiểm chứng: Win11 MSYS2: `seq`, `seq_simd`, `omp`, `mpi`, `debug`, `test` (4 target) và `test_mpi` (`ranks=2, 4`) PASS; `make -n asan` exit `0`.
- Commit/issue liên quan: Nhánh `duong` merge `main`

### D6
- Thời gian: 2026-12-07
- Người sử dụng: Dương
- Công cụ/mô hình: Antigravity (Google DeepMind)
- Mục đích: Hỗ trợ viết và test biến thể K-means OpenMP gộp 1-pass căn lề 64B + SIMD.
- Prompt hoặc tóm tắt prompt: Đưa ý tưởng gộp pha gán cụm và tích lũy cục bộ (`#pragma omp simd`), gợi ý ca test biên.
- Kết quả: Thêm `run_kmeans_omp_fused_padded_simd` và helper trong `src/kmeans/kmeans_omp.cpp`; mở rộng `tests/test_kmeans.cpp`.
- Phần đã sử dụng: Bản nháp hàm mới và test mở rộng.
- Chỉnh sửa của nhóm: Kiểm tra `NaN`/`Inf` đối xứng.
- Kiểm chứng: Biên dịch cô lập `seq`/`seq_simd`/`mpi` exit `0`; `CR = 0`.
- Commit/issue liên quan: Nhánh `duong`

### D7
- Thời gian: 2026-12-09
- Người sử dụng: Dương
- Công cụ/mô hình: Antigravity (Google DeepMind)
- Mục đích: Rà nhiễu phép đo trong script benchmark và chạy loạt đo số luồng, biến thể, phân bố dữ liệu.
- Prompt hoặc tóm tắt prompt: Nhờ phản biện rủi ro rò biến `OMP_*`, cách chọn `p_opt` và phương án dự phòng timeout trước khi tự chạy đo (`1 nháp + 7 đo`).
- Kết quả: Thu `288` dòng thô (`a2_kmeans_runs.csv`), `36/36` nhóm `OK` (`a2_summary.csv`).
- Phần đã sử dụng:(2 tập `1M` đều/lệch) và test đi kèm.
- Chỉnh sửa của nhóm: Tách commit sạch trước khi đo, ưu tiên lõi vật lý nếu lệch `< 3%`, lọc khóa `max_iter` khi so sai số SSE và chặn `NaN`/`Infinity`.
- Kiểm chứng:  `max(rel_sse_diff_seq) = 5.55e-14 < 1e-6`, `CR=0`; `py_compile`, `tests/test_kmeans_cli_and_bench.py` (`18/18`), `test` (`9/9`), `test_mpi` PASS.
- Commit/issue liên quan: Nhánh `duong` (`0ec608a`)

### D8
- Thời gian: 2026-12-10
- Người sử dụng: Dương
- Công cụ/mô hình: Antigravity (Google DeepMind)
- Mục đích: Gỡ lỗi Windows đẩy tiến trình nền sang E-core và chạy loạt đo mở rộng theo `N`, `D`, `K`.
- Prompt hoặc tóm tắt prompt: Đưa hiện tượng bản tuần tự chậm bất thường (`+42%`) để AI cùng chẩn đoán; chốt cờ ưu tiên tiến trình rồi tự đo lại.
- Kết quả: Giữ nguyên dữ liệu trước.
- Phần đã sử dụng: Cập nhật `scripts/run_benchmarks.py` (`--append`, `--win-high-priority`), `scripts/gen_large_synthetic.py` (`D={8,32,64}`) và test.
- Chỉnh sửa của nhóm: giảm mạnh dao động `seq_simd`/`seq`.
- Kiểm chứng:`max(rel_sse_diff_seq) = 2.91e-14 < 1e-6`, `bin_sha256` khớp, `CR=0`; test Python và C++ PASS.
- Commit/issue liên quan: Nhánh `duong` (`59f2eb7`, `cbe0dc9`)



### D9
- Thời gian: 2026-12-10
- Người sử dụng: Dương
- Công cụ/mô hình: Antigravity (Google DeepMind)
- Mục đích: Hỗ trợ cài đặt, gỡ lỗi đồng bộ và viết test cho K-means MPI.
- Prompt hoặc tóm tắt prompt: Chốt thiết kế `MPI_Scatterv`/`Allreduce`/`Gatherv` và đồng bộ ngoại lệ 2 chặng, nhờ phản biện rủi ro.
- Kết quả: Tạo `src/kmeans/kmeans_mpi.cpp`, `src/kmeans/main_kmeans_mpi.cpp`, `tests/test_mpi.cpp`; cập nhật `Makefile`, `kmeans_common.hpp`, `main_kmeans.cpp`, test Python.
- Phần đã sử dụng: Bản thảo `run_kmeans_mpi`, guard RAII cho kiểu MPI/phiên MPI và khung test đa tiến trình.
- Chỉnh sửa của nhóm: Vá giải phóng kiểu MPI khi lỗi commit và thêm ca biên `K=0`, sai kích thước tâm, `tol` chưa hội tụ.
- Kiểm chứng: Build sạch không cảnh báo; `test` (`9/9`), `test_mpi` (`ranks=1, 2, 4`), `tests/test_kmeans_cli_and_bench.py -v` (`19/19`) PASS; `CR=0`.
- Commit/issue liên quan: Nhánh `duong`


## Phần B: Quỳnh Anh (nhánh `quynhanh`)

### QA1
- Thời gian: 2026-12-07
- Người sử dụng: Quỳnh Anh
- Công cụ/mô hình: Antigravity (Google DeepMind)
- Mục đích: Cài đặt MSYS2 UCRT64 và ghi cấu hình máy chuẩn A1.
- Prompt hoặc tóm tắt prompt: Hỏi lệnh cài `g++`/OpenMP, lệnh PowerShell đo phần cứng và mẫu bảng cấu hình máy.
- Kết quả: Máy A1 (`i7-13620H`, 10 lõi/16 luồng, `15.64 GiB` RAM, Windows 11); bổ sung mục `8.1` vào `docs/interface_contract.md`.
- Phần đã sử dụng: Lệnh cài đặt, lệnh đo WMI/CIM và khung bảng.
- Chỉnh sửa của nhóm: Chốt phương án chạy `N=1e8` khi tắt app nền (dự phòng `5e7`) do RAM trống lúc đo còn `~5.65 GiB`; kiểm `.gitignore` chặn `data/raw/`.
- Kiểm chứng: Biên dịch và chạy thử C++17 + OpenMP ra `_OPENMP=202111`, `max_threads=16`, `sum=16`; `git status` sạch.
- Commit/issue liên quan: `1057940`, `857fc84` (nhánh `quynhanh`)

### QA2
- Thời gian: 2026-12-07
- Người sử dụng: Quỳnh Anh
- Công cụ/mô hình: Claude Code (Anthropic)
- Mục đích: Dựng 3 script chuẩn bị dữ liệu A2 và tạo bộ mẫu `data/sample/`.
- Prompt hoặc tóm tắt prompt: Gợi ý viết nháp script độc lập với mã C++.
- Kết quả: `binfmt.py`, `gen_large_synthetic.py`, `prepare_kaggle.py`, 2 mẫu tổng hợp `2000x12` và `data/sample/motor_sample.bin`.
- Phần đã sử dụng: Bản nháp 3 script sau khi Quỳnh Anh rà soát.
- Chỉnh sửa của nhóm: Chạy trên `measures_v2.csv` thật (`1,330,816 x 12`); sửa PR #7 để dùng `arr.tofile`, tự tạo thư mục cha, chặn `--std inf` và báo lỗi gọn cho CSV hỏng.
- Kiểm chứng: Kiểm header/kích thước/`isfinite`, tính tất định theo seed, thử ca biên CSV thiếu cột hoặc ô chữ đều báo lỗi gọn.
- Commit/issue liên quan: `e142e9a`, `91d7776`, `9d0aec3`, `17cbeac`, `9b76a25`, PR #7 (nhánh `quynhanh`)

### QA3
- Thời gian: 2026-12-07
- Người sử dụng: Quỳnh Anh
- Công cụ/mô hình: Claude Code (Anthropic)
- Mục đích: Gợi ý viết khung các biến thể A1 không MPI và bộ test `tests/test_dot.cpp`.
- Prompt hoặc tóm tắt prompt: Phản biện đặc tả A1 (tham chiếu Kahan, JSON, test biên).
- Kết quả: `dot_types.hpp`, `dot_common.hpp`, `dot_variants.hpp`, `dot_seq.cpp`, `dot_seq_simd.cpp`, `dot_omp.cpp`, `main_dot.cpp`, `tests/test_dot.cpp`.
- Phần đã sử dụng: Toàn bộ mã sau khi Quỳnh Anh rà soát.
- Chỉnh sửa của nhóm: *(Quỳnh Anh bổ sung sau khi rà soát và build lại trên Windows MSYS2 UCRT64 bằng `mingw32-make`.)*
- Kiểm chứng: Build/test Linux (`seq`, `seq_simd`, `omp`, `debug`, `asan`) PASS; chưa chạy máy Windows chuẩn. `rel_error` tuần tự vượt nhẹ `1e-11` ở `N=2e7` (`~1.3e-11`) và `N=1e8` (`~4.3e-11`).
- Commit/issue liên quan: PR nhánh `a1-dot`



### QA4
- Thời gian: 2026-12-08
- Người sử dụng: Quỳnh Anh
- Công cụ/mô hình: Claude Code (Anthropic)
- Mục đích: Phản biện trường hợp biên và hỗ trợ viết bộ ghi lịch sử SSE sau tính toán (`--sse-log`).
- Prompt hoặc tóm tắt prompt: Nêu yêu cầu chống nhiễu I/O và các ràng buộc (`binary | trunc`, locale `C`, chặn `NaN`/`Inf`, kiểm `flush`/`close`, test biên `tol`) để AI gợi ý các trường hợp test.
- Kết quả: `src/kmeans/sse_log.hpp`, test `test_write_sse_log`/`test_tol_mode_edges` trong `test_kmeans_base.cpp`, cập nhật `docs/interface_contract.md`.
- Phần đã sử dụng: Toàn bộ mã sau khi Quỳnh Anh rà soát.
- Chỉnh sửa của nhóm: *(Quỳnh Anh bổ sung sau khi rà soát.)*
- Kiểm chứng: `mingw32-make test` (Win11 MSYS2, g++ 16.2) PASS cả `_debug`. Sửa kỳ vọng tính tay ở test biên vòng 2 (`changed_points`: `1`, không phải `2`).
- Commit/issue liên quan: Nhánh `quynhanh` (commit ghi lịch sử `--sse-log` và commit tài liệu)



## Tuyên bố
Nhóm chịu trách nhiệm về tính đúng đắn, bản quyền, số liệu thực nghiệm và mọi nội dung đã nộp.
