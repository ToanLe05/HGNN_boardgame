# Mini Hexchess HGNN pipeline

Package riêng theo Chess: luật/encoding/hypergraphs, supervised, bounded teacher, self-play/replay SAC, ModuleESP, strict checkpoint, report và notebook. Không dùng engine cờ vua8×8 để giả Mini Hexchess.

## Luật và protocol

Mini Hexchess37 ô, mỗi bên K/R/B/N và5 tốt; không hậu, nhập thành, tốt đi đôi hoặc en passant. King12 hướng, rook6 hướng tiếp giáp, bishop6 đường chéo hex, knight các bước nhảy hex. Tốt tiến1 và bắt theo hướng chéo hex; phong R/B/N. Mỗi move UCI như `a2d4`, phong `d6e7r` là MỘT ply, không phải hai lượt của cùng người.

Luật qua pyffish==0.0.90 và cấu hình Betza isomorphic công khai của Fairy-Stockfish, lưu trong variants.ini. Mask7×7 chỉ37 ô có |file-rank|<=3; ký hiệu tọa độ này là của engine, khác ký hiệu bàn Green Chess. Bộ nạp ánh xạ snapshot chính xác, không đoán SAN.

Protocol runtime: stalemate hòa, tự động hòa sau100 halfmoves không tốt/capture, tắt repetition. Đây là lựa chọn công bố để training/replay xác định; không tuyên bố mô phỏng mọi quyền claim của trọng tài. Ludii dùng counter reset khác nên oracle đối chiếu movement/promotion/ownership, không khẳng định hai draw protocol giống nhau. Ván source có thể kết thúc sớm theo luật server; giữ kết quả nguồn.

Không đọc nhầm mô tả thứ cấp nói2 xe/tượng/mã hoặc cạnh5: setup đã kiểm là9 quân mỗi bên,37 ô. Queen được định nghĩa trong resource Ludii chung nhưng không có ở setup hoặc lựa chọn phong.

## Biểu diễn

X[37,18]: ô rỗng/10 loại quân theo bên, lượt, tọa độ, counter, check, source/target nước cuối. H gồm neighborhood6 hướng và footprint các nước hợp lệ theo quân của bên đến lượt. Candidates chỉ chứa nước hợp lệ, endpoint source/target,8 action features gồm capture/promotion. Không đưa kết quả nguồn vào input. Checkpoint có game/representation/features và SHA256 variants.ini.

Snapshot giữ FEN root và lịch sử đầy đủ. Tính luật từ FEN hiện tại vì không có repetition trong protocol; test đối chiếu incremental FEN với replay engine toàn lịch sử. SAC dùng transition giữa lượt của cùng người; phong là atomic move; chỉ game hoàn tất vào replay, không gán hòa khi cắt vận hành. ESP dùng validation và lịch hai bên cân bằng, từ chối generation có ván bị cắt. `puzzle_accuracy` của lõi ở đây đo độ khớp các đoạn ván, không phải puzzle benchmark.

## Dữ liệu thật

[Data/MiniHexchess](../Data/MiniHexchess/README.md):30 trang ván Mini Hexchess và snapshot công khai Green Chess, khoảng1,01 MB game files. Không đăng nhập hoặc gửi tin nhắn; chỉ GET trang và POST read-only `positions` như client của server. Source bytes, parameters và SHA256 được giữ; không thực thi JS tải xuống.

22 bản ghi kết thúc được nhận,8 bị loại do trạng thái không hỗ trợ/chưa kết thúc. Mỗi chuyển snapshot phải khớp DUY NHẤT một nước hợp lệ, bao gồm capture/promotion, từ setup chuẩn. Tài khoản đăng ký không phải chứng nhận độc lập rằng không dùng trợ giúp. Không gán giấy phép CC của hình ảnh trên site cho corpus ván.

Chưa có puzzle solution corpus tải được. Chọn8 ply rõ ràng, không gọi đó là độ dài puzzle.8 ván quá ngắn bị loại khi cắt;5 segment khai cuộc trùng vị trí chéo split bị bỏ nguyên đoạn.14 ván đủ dài tạo23 segments/184 rows: train144, validation16, test24. Prefix được giữ. Target là nước thật; value theo kết quả server từ góc nhìn người đến lượt, không phải minimax value. Validation/test hiện chỉ có đoạn cuối; mẫu nhỏ, theo thời gian listing, không đại diện cộng đồng.

## Chạy từ gốc

```sh
python -m MiniHexchess.fetch_data
python -m MiniHexchess.real_data --fallback-plies 8 --export-rows Data/MiniHexchess/rows.jsonl
python -m Data.train --game MiniHexchess --epochs 10 --output /LOCAL_HOME/Downloads/AI-Work/outputs/mini-hexchess/supervised
python -m MiniHexchess.self_play --train --games 10 --max-plies 1200 --checkpoint /LOCAL_HOME/Downloads/AI-Work/outputs/mini-hexchess/supervised/supervised_best.pt
python -m MiniHexchess.population --dataset Data/MiniHexchess/rows.jsonl --checkpoint /LOCAL_HOME/Downloads/AI-Work/outputs/mini-hexchess/supervised/supervised_best.pt --max-plies 1200
python -m MiniHexchess.report_pipeline --dataset Data/MiniHexchess/rows.jsonl --epochs 10 --games 10 --max-plies 1200
python -m MiniHexchess.ludii_oracle --games 4 --plies 120
python -m unittest discover -s MiniHexchess/tests -v
```

Default max_plies400 là giới hạn vận hành; tăng nếu rollout bị cắt. `--resume` của self_play tải learner đầy đủ và replay từ output nếu có. Teacher negamax có depth/node budget, heuristic chỉ để chọn policy, không đổi thành value; hết budget từ chối phát nhãn. Không tự sinh teacher data rồi gọi đó là ván người tải được.

Import không tải dữ liệu/train/JVM; pyffish đăng ký config trong process. Java chỉ cần cho oracle. Reuse AI-Work/work/xiangqi-venv; model/log mặc định ở AI-Work/outputs/mini-hexchess. [Nguồn](SOURCES.md), [xác minh](VALIDATION.md), [notebook](pipeline.ipynb).

## Cập nhật huấn luyện 10/11/2026

Lõi và adapter đã có ngân sách actor SAC sau warmup, node mask, tùy chọn chuẩn hóa HGNN và mutation sigma 0.01 kèm probe validation. Xem [cấu hình, log và tương thích checkpoint](../TRAINING_IMPROVEMENTS.md). Model mới mặc định `symmetric`/`masked`; checkpoint cũ giữ `mean`/`all`.

## Bộ metric đánh giá

Đã có validation CE/accuracy/value error, score W/D/L với đối thủ cố định và đổi bên, telemetry bước/thời gian/update, learning curve, zero-shot/fine-tune, AUC/ngưỡng và forgetting. Xem [giao thức và cách chạy](../METRICS.md).
