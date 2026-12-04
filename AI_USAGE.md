# Nhật ký sử dụng AI (AI Usage Log)

Ghi nhận đầy đủ việc sử dụng công cụ AI trong quá trình thực hiện bài tập lớn theo yêu cầu minh bạch học thuật (Mục B.2). Mỗi mục cần gắn với Pull Request hoặc mã commit tương ứng.

## Lịch sử

### 1
- Thời gian: 2026-12-02 – 2026-12-04
- Người sử dụng: Dương (`TrnDuowg`)
- Công cụ/mô hình: Antigravity (Google DeepMind) + Phản biện chéo từ mô hình ngoài
- Mục đích: Thiết kế quy trình PCAM định hướng, lập kế hoạch thực nghiệm OFAT, phản biện cấu trúc dự án/Makefile/Git và dựng khung thư mục ban đầu (`T01`).
- Prompt hoặc tóm tắt prompt: Thảo luận phương án thiết kế PCAM và lịch 23 ngày cho bài A1 (tích vô hướng) và A2 Chủ đề 6 (K-means song song); phản biện tính hợp lệ của bảng theo dõi tiến độ, cấu trúc thư mục, cờ biên dịch và quy trình nhánh Git; dựng bộ tệp khung ban đầu.
- Kết quả: Chốt kế hoạch thực nghiệm OFAT, bảng theo dõi Google Sheet 1 tab, và khung thư mục ban đầu (`.gitignore`, `.gitattributes`, `README.md`, `THIRD_PARTY_NOTICES.md`, `AI_USAGE.md`, `CONTRIBUTIONS.md`, `requirements.txt`).
- Phần đã sử dụng: Toàn bộ cấu trúc thư mục và các tệp cấu hình/tài liệu khung ban đầu của `T01`.
- Chỉnh sửa của nhóm: Điều chỉnh lịch thực tế từ 02/12 đến 25/12, chốt bộ dữ liệu Kaggle *Electric Motor Temperature*, tách nhánh `duong` và `quynhanh` làm việc qua Merge Commit.
- Kiểm chứng: Rà soát thủ công cây thư mục, kiểm tra các mẫu loại trừ trong `.gitignore` (chặn dữ liệu lớn, `kaggle.json`, `.env*`, PDF tham khảo ở thư mục gốc nhưng giữ `data/sample/*.bin`).
- Commit/issue liên quan: `[Cập nhật sau khi push T01]`

## Tuyên bố
Nhóm chịu trách nhiệm về tính đúng đắn, bản quyền, số liệu thực nghiệm và mọi nội dung đã nộp.
