# UCT — MÃ GIẢ

Vai trò: **fixed_opponent**; nhóm: `fixed_opponent`.

Giữ: UCT tree policy và rollout policy đã pin.

Cầu nối: Exact project dynamics, terminal reward perspective và seed tách theo trận.

Huấn luyện: Không train trong frozen track. Nếu có train/fine-tune phải tạo nhánh mới có provenance riêng.

Điều kiện/chặn: **Search-only: không có policy-only forward track.**

Giả định source ở `../upstream`; không tuyên bố source/checkpoint đã tải hoặc đúng paper. Xem `spec.json`. Với KLENT, các file triển khai thật ở thư mục cha giữ nguyên.

Các file `.pseudo.py` là thiết kế có TODO chủ động dừng. `adapter` nối luật/trạng thái/nước đi; `train` giữ bản sắc phương pháp; `finetune` tách native/our_pipeline; `test` dùng evaluator chung đóng băng. Với đối thủ random/search/engine hoặc phép transform, hàm train ghi rõ không áp dụng hoặc phụ thuộc trainer khác, không giả có bước train.

Điền hồ sơ khác biệt theo `../../Pseudocode/MODIFICATIONS_TEMPLATE.md` trước khi bật implementation thật.
