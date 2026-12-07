# ProjectHGNN — MÃ GIẢ

Vai trò: **adapted_backbone**; nhóm: `architecture`.

Giữ: kiến trúc HGNN dự án và cấu hình phiên bản đã khóa.

Cầu nối: Đọc cùng thông tin X/H/history/candidates hợp lệ; giữ thông tin quyền đặc biệt, lượt và global actions. Graph projection/pooling/padding phải có báo cáo.

Huấn luyện: Gắn candidate policy/value head cùng contract; chạy bốn pipeline supervised, supervised+SAC, supervised+EA, supervised+SAC+EA; tuning riêng cùng ngân sách.

Điều kiện/chặn: **Cần action head rời rạc, node mask, dimension audit; không dùng checkpoint node classification làm agent đã học chơi cờ.**

Giả định source ở `../upstream`; không tuyên bố source/checkpoint đã tải hoặc đúng paper. Xem `spec.json`. Với KLENT, các file triển khai thật ở thư mục cha giữ nguyên.

Các file `.pseudo.py` là thiết kế có TODO chủ động dừng. `adapter` nối luật/trạng thái/nước đi; `train` giữ bản sắc phương pháp; `finetune` tách native/our_pipeline; `test` dùng evaluator chung đóng băng. Với đối thủ random/search/engine hoặc phép transform, hàm train ghi rõ không áp dụng hoặc phụ thuộc trainer khác, không giả có bước train.

Điền hồ sơ khác biệt theo `../../Pseudocode/MODIFICATIONS_TEMPLATE.md` trước khi bật implementation thật.
