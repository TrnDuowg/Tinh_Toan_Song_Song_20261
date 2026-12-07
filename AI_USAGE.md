# Nhật ký sử dụng AI (AI Usage Log)

Ghi nhận đầy đủ việc sử dụng công cụ AI trong quá trình thực hiện bài tập lớn theo yêu cầu minh bạch học thuật (Mục B.2). Mỗi mục cần gắn với Pull Request hoặc mã commit tương ứng.

## Phạm vi sử dụng AI
- **Vai trò của AI trong bài tập lớn (chỉ dùng tham khảo và hỗ trợ có kiểm soát):**
  - **Nhóm dùng AI để:** Tra cứu khái niệm và cấu trúc chuẩn (PCAM, OpenMP, tránh false sharing); phản biện kế hoạch thí nghiệm OFAT; gợi ý ca kiểm thử biên; giải thích lỗi biên dịch/sanitizer; tham khảo mẫu cấu hình ban đầu (`.gitignore`, `.gitattributes`, `CONTRIBUTING.md`, mẫu PR) và tham khảo gợi ý cho một vài đoạn mã kỹ thuật nhỏ.
  - **Nhóm trực tiếp tự làm:** Dương và Quỳnh Anh viết mã nguồn thuật toán A1 & A2 trong đó có sự trợ giúp của AI, tự xây dựng script xử lý dữ liệu/đo đạc/biểu đồ, tự đọc hiểu và chỉnh sửa lại mọi đoạn tham khảo, tự chạy toàn bộ bộ test (`mingw32-make test`, `mingw32-make debug`), trực tiếp thu số liệu thực nghiệm trên máy chuẩn Windows (MSYS2 UCRT64) và viết Báo cáo/Slide.
  - **Không sử dụng AI cho:** Giao AI viết trọn gói thuật toán hoặc toàn bộ bài tập lớn; dùng AI tạo số liệu, log hay biểu đồ giả; che giấu việc sử dụng AI; đưa khóa truy cập (`kaggle.json`, `.env*`) hay thông tin cá nhân lên dịch vụ công cộng.

## Lịch sử

### 1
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

### 2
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

### 3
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

### 4
- Thời gian: 2026-12-07
- Người sử dụng: Quỳnh Anh
- Công cụ/mô hình: Antigravity (Google DeepMind)
- Mục đích: Thiết lập nhánh cá nhân `quynhanh`, tải bộ dữ liệu Kaggle vào `data/raw/`, đo thông số máy chuẩn A1 (`T04`), cài đặt toolchain MSYS2 UCRT64 (`g++`, `libgomp`, `mingw32-make`) và cập nhật thông số lên `docs/interface_contract.md` cùng Google Sheet theo dõi.
- Prompt hoặc tóm tắt prompt: Kéo repo và đọc các tài liệu `.md`/Google Sheet kế hoạch; tạo nhánh `quynhanh`; tải bộ dữ liệu *Electric Motor Temperature* về `data/raw/`; đo chi tiết CPU/RAM/OS của máy tính hiện tại; cài MSYS2 UCRT64 (`g++ 16.2.0`, `libgomp`, `mingw32-make`) và thêm vào `PATH`; ghi cấu hình máy A1 vào `docs/interface_contract.md` và cập nhật Google Sheet.
- Kết quả: Hoàn thành `T04` cho Máy A1 (`i7-13620H`, 10 lõi/16 luồng, `15.64 GiB` RAM DDR5-5200 single-channel, Windows 11 Build `26100`, `g++ 16.2.0`, `libgomp 16.2.0-7`, `GNU Make 4.4.1`, `Python 3.13.15`); bổ sung mục 8.1 vào `docs/interface_contract.md`.
- Phần đã sử dụng: Quy trình cài đặt MSYS2 UCRT64, lệnh đo phần cứng WMI/CIM trên PowerShell và bảng tóm tắt cấu hình mục 8.1 trong `docs/interface_contract.md`.
- Chỉnh sửa của nhóm: Đối chiếu ngưỡng RAM khả dụng thực tế (`~5.65 GiB` trống lúc đo) để chốt phương án chạy `E03` (`N = 1e8` khi tắt ứng dụng nền, dự phòng `5e7`) và kiểm tra `data/raw/` bị `.gitignore` chặn.
- Kiểm chứng: Biên dịch và chạy thử chương trình C++17 + OpenMP với `-std=c++17 -O3 -march=native -Wall -Wextra -Werror -fopenmp` cho kết quả `_OPENMP=202111`, `max_threads=16`, `sum=16`; xác nhận `git status` sạch, không sót dữ liệu lớn.
- Commit/issue liên quan: `1057940` (và commit cập nhật `AI_USAGE.md` trên nhánh `quynhanh`)

## Tuyên bố
Nhóm chịu trách nhiệm về tính đúng đắn, bản quyền, số liệu thực nghiệm và mọi nội dung đã nộp.
