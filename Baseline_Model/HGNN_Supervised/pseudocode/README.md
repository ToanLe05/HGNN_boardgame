# HGNN_Supervised — MÃ GIẢ

Vai trò: **project_ablation**; nhóm: `ablation`.

Giữ: SFT only; self-play SAC off, evolution off.

Cầu nối: Dùng chính native encoder/actions của game, cùng feature schema và cùng HGNN.

Huấn luyện: Nạp cùng checkpoint sau SFT theo game/seed; nhánh SFT-only đóng băng; tính mọi lượt đánh giá quần thể vào chi phí.

Điều kiện/chặn: **Có checkpoint SFT fingerprint giống nhau; mutation variant phải được nêu trước khi xem test.**

Giả định source ở `../upstream`; không tuyên bố source/checkpoint đã tải hoặc đúng paper. Xem `spec.json`. Với KLENT, các file triển khai thật ở thư mục cha giữ nguyên.

Các file `.pseudo.py` là thiết kế có TODO chủ động dừng. `adapter` nối luật/trạng thái/nước đi; `train` giữ bản sắc phương pháp; `finetune` tách native/our_pipeline; `test` dùng evaluator chung đóng băng. Với đối thủ random/search/engine hoặc phép transform, hàm train ghi rõ không áp dụng hoặc phụ thuộc trainer khác, không giả có bước train.

Điền hồ sơ khác biệt theo `../../Pseudocode/MODIFICATIONS_TEMPLATE.md` trước khi bật implementation thật.
