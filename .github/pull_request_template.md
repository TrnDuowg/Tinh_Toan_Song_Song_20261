## Mục đích thay đổi
Pull Request này giải quyết việc gì (gắn mã Task trên bảng tiến độ nếu có)?

## Người phụ trách
Ai thực hiện và ai phụ trách kiểm tra chéo phần thay đổi này?

## Các file thay đổi
- 

## Kiểm thử
- [ ] Biên dịch sạch không cảnh báo (`-Wall -Wextra -Werror`, không bật `-ffast-math`).
- [ ] Bộ kiểm thử liên quan chạy đạt (`mingw32-make test` và `mingw32-make debug` với mã C/C++; chạy `make asan` trên Linux/CI nếu có).
- [ ] Các vùng OpenMP mới/sửa đều khai báo `default(none)` và giữ đúng tính tuần tự tương đương.
- [ ] Giao diện hàm, định dạng `.bin`, cờ CLI và CSV khớp với `docs/interface_contract.md`.
- [ ] Không sửa ngoài phạm vi hoặc làm hỏng phần code của thành viên còn lại.

## Ảnh hưởng đến giao diện / hợp đồng dữ liệu
- [ ] Không thay đổi giao diện (`.bin`, CLI, struct, CSV).
- [ ] Có thay đổi giao diện (đã thống nhất và cập nhật `docs/interface_contract.md`).

Chi tiết:

## Minh chứng kiểm thử & AI_USAGE
Dán kết quả chạy test / lệnh đã kiểm tra và ghi mã mục tương ứng trong `AI_USAGE.md` (`D*` cho Dương hoặc `QA*` cho Quỳnh Anh, nếu có dùng AI).
