# Watermelon Chess — tình trạng tìm dữ liệu

Đã tìm Watermelon Chess / Xi Gua Qi / 西瓜棋 và kiểm tra implementation công khai, tài liệu luật cùng Ludii. **Chưa tìm được corpus có lời giải puzzle hoặc ván human-vs-human có thể tải và xác định nguồn phù hợp.** Không khẳng định không tồn tại dữ liệu ở mọi nơi.

[manifest.json](manifest.json) giữ ngày tìm, các URL đã kiểm tra và trạng thái0 byte corpus. `segments.jsonl` rỗng được tạo bởi loader để biểu thị đúng tình trạng; không có dữ liệu máy được gắn nhãn thành người. Không lấy game ghép trái cây Suika, mã triển khai game, rule file hoặc trajectory notebook làm dữ liệu human.

Bộ nạp chờ nguồn tương thích: [WatermelonChess/real_data.py](../../WatermelonChess/real_data.py). Thêm file JSONL có `observation` (snapshot đầy đủ), `moves` (source:target:victim) và metadata, đăng ký entry kind puzzle/human_game kèm URL/quyền dùng/SHA256 trong manifest. Sau đó chạy `python -m WatermelonChess.real_data`; L được lấy từ puzzle hợp lệ, hoặc `--fallback-plies` khi chọn rõ độ dài khác. Không thiếu puzzle rồi tự gọi fallback là tương đương puzzle.

Xem [pipeline](../../WatermelonChess/README.md) và [nguồn](../../WatermelonChess/SOURCES.md). Fixture synthetic chỉ ở tests/AI-Work validation và được ghi nhãn rõ, không nằm trong corpus này.
