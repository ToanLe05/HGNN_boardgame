# Mini Hexchess supervised data

Nguồn [Green Chess](https://greenchess.net/games.php?v=mini-hex):30 trang game +30 response snapshots,1006559 byte trong manifest; listing.html giữ làm tài liệu tham chiếu. SHA256, URL và read-only request parameters trong manifest.json. Không áp giấy phép ảnh của server cho corpus ván.

22 record kết thúc được nhận;8 bị loại có audit. Snapshot đầu phải đúng setup; mỗi snapshot sau khớp duy nhất1 move hợp lệ của engine, kể cả promotion. Tọa độ UI xoay sang engine bằng x=6-row, y=9-column-row. Không thực thi source JS hoặc đoán SAN. Tài khoản không phải chứng nhận độc lập không có trợ giúp.

Chưa có puzzle corpus; chọn8 ply rõ ràng.8 ván ngắn hơn16 ply bị loại khi cắt;5 segment trùng vị trí chéo split bị bỏ.14 ván tạo23 segments/184 policy/value rows:144/16/24. Game không có swap; giữ prefix và toàn lịch sử trước đoạn. Kết quả theo nguồn, không phải giá trị minimax. Validation/test chỉ có ending; chưa có puzzle benchmark.

```sh
python -m MiniHexchess.fetch_data
python -m MiniHexchess.real_data --fallback-plies 8 --export-rows Data/MiniHexchess/rows.jsonl
python -m Data.train --game MiniHexchess --epochs 10 --output /LOCAL_HOME/Downloads/AI-Work/outputs/mini-hexchess/supervised
```

[Pipeline](../../MiniHexchess/README.md), [nguồn](../../MiniHexchess/SOURCES.md), [kiểm chứng](../../MiniHexchess/VALIDATION.md).
