# Mu Torere — puzzle chiến thuật

Đã tải hai ảnh chiến thuật gốc từ [Board and Pieces](https://sites.google.com/site/boardandpieces/list-of-games/mu-torere), tổng **79.002 byte**; chép thành4 task với **5 hàng policy**, giữ **2 nhóm sơ đồ gốc**. Không dùng sơ đồ thứ3 của trang vì áp dụng biến thể khác.

- raw/board-and-pieces-strategy-{1,2}.png: ảnh gốc, URL/SHA256 trong manifest.json.
- puzzle-records.jsonl: bản chép dẫn xuất; mỗi sơ đồ có bài tránh bẫy và bài trừng phạt blunder theo nước trang nêu. Phương án phòng thủ suy ra từ đối chiếu hai lựa chọn, đã kiểm tra bằng tablebase. White=P1, Black=P2, tâm0 và giữ labels1–8 của ảnh.
- puzzle-rows.jsonl:5 target solver-only, snapshot giữ lịch sử, value=None. Luật và giá trị minimax đều đã kiểm tra.
- Chỉ có2 sơ đồ nên **không đủ3 nguồn độc lập để chia train/validation/test**. Các biến của cùng sơ đồ không được tách sang các split. segments rỗng; manifest chuẩn bị ghi insufficient_independent_sources_for_three_splits.

```python
from MuTorere.real_data import load_puzzle_rows
from MuTorere.supervised import cache_row
samples = [cache_row(row) for row in load_puzzle_rows("Data/MuTorere")]
```

Đã train thử policy trên cả5 hàng, không đánh giá held-out. Quyền ảnh thuộc nguồn/credit Pentagames do trang dẫn; không tự gán license CC khi không được công bố. Bản chép ghi transformation và kiểm tra riêng, không gọi là trận người.

[AiAi report](https://mrraow.com/uploads/AiAiReports/Mu%20Torere/Mu%20Torere.html) có9 puzzle từ1.000 ván máy nhưng vẫn gặp lỗi TLS/HTTP406 và browser timeout. Có thể thử lại `python -m MuTorere.fetch_data`; TLS verification bật và tối đa3MB. AiAi lỗi không xóa mẫu Board and Pieces đã tải. Assets nếu lấy được chưa tự thành nhãn policy.

Chưa tải được corpus human-vs-human. Generated tablebase không phải dữ liệu tải từ AiAi hoặc ván người. Xem [pipeline](../../MuTorere/README.md) và [nguồn](../../MuTorere/SOURCES.md).
