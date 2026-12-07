# Score Four supervised data

Nguồn [T11retsujitu/ScoreFourAI](https://github.com/T11retsujitu/ScoreFourAI): opening book1.221 thế,**49.567 byte gốc**. Tổng6 file/99.534 byte gồm source/docs tham chiếu; không tính segments/rows dẫn xuất. URL, commit, SHA256 và xuất xứ trong [manifest.json](manifest.json).

Đây là **engine analysis khai cuộc**, không phải ván người hoặc puzzle chứng minh thắng. Loại345 mục depth=0, nhận876 policy rows có depth10/14/16; train613, validation131, test132. Tất cả value=`None`; score thô giữ làm metadata và không vào tensor.

[Bộ nạp](../../ScoreFour/real_data.py) giải mã canonical128-bit key, kiểm64 ô, gravity, parity/số quân, target, nonterminal và đối xứng D4. Split theo thế canonical; loader/trainer từ chối trùng D4 chéo split. Đây là held-out states trong **cùng một book**, không phải các ván/book độc lập. Các thế có quan hệ khai cuộc nên không diễn giải test accuracy thành sức cờ.

Mỗi segment kind=`analysis` chứa một đề xuất. Nguồn chỉ cung cấp bitboard, không có full game history; không tạo lịch sử giả hoặc cắt endgame từ dữ liệu không có ván. Chưa tải được human/puzzle corpus phù hợp.

```sh
python -m ScoreFour.fetch_data
python -m ScoreFour.real_data --min-depth 1 --export-rows Data/ScoreFour/rows.jsonl
python -m Data.train --game ScoreFour --epochs 10 \
  --output /LOCAL_HOME/Downloads/AI-Work/outputs/score-four/supervised
```

`fetch_data` dùng manifest như source lock và kiểm hash; nếu upstream đổi nội dung thì từ chối thay bằng file khác hash. Các file Python tải ở đây chỉ là tài liệu schema, không được thực thi. Không thấy giấy phép repository/dataset rõ ràng ở commit nguồn đã kiểm; giữ source/credit, không tự gán giấy phép mở.

Xem [pipeline](../../ScoreFour/README.md), [nguồn](../../ScoreFour/SOURCES.md), [xác minh](../../ScoreFour/VALIDATION.md).
