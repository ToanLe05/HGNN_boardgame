# Checker — dữ liệu supervised

ACF là nguồn ván người English 8x8. Các ZIP Beginner/Gem/Gould phần lớn chỉ có vị trí, không có nước giải: giữ nguyên nhưng không dùng làm policy targets. Midget Problems có lời giải và được replay với FEN setup. Không đoán quy ước winner từ PDN lịch sử; value=None.

Dữ liệu gốc: **3,748,452 byte**, 5 file; xem [manifest.json](manifest.json) cho URL, SHA256, credit và quyền sử dụng của từng file.

Mẫu chuẩn bị: 64 puzzle tham chiếu, 32 ván người đã replay; giữ 115 segments sau lọc trùng/độ dài. Theo nhóm: `{'puzzle': 62, 'opening': 24, 'ending': 29}`.

Dữ liệu đã chuẩn bị nằm ở [segments.jsonl](segments.jsonl); phân bố L, split và lý do loại trong [segments.manifest.json](segments.manifest.json). Đây là đoạn L ply đầu/cuối, không đảm bảo đoạn cuối đã vào tàn cuộc ít quân.

Bộ nạp: [Checker/real_data.py](../../Checker/real_data.py). Hướng dẫn và nguồn đầy đủ: [Data/README.md](../README.md).

```sh
python -m Checker.real_data --max-puzzles 64 --max-games 32
python -m Data.train --game Checker --output /LOCAL_HOME/Downloads/AI-Work/outputs/Checker-supervised --epochs 10
```
