# Hex — pipeline HGNN

Pipeline riêng dùng lại `hgnn_boardgame` và các bước của Chess: biểu diễn → supervised → self-play/replay discrete SAC → ESP → checkpoint/báo cáo. Không import luật Hex vào lõi Agent.

## Luật và biểu diễn

Hex tiêu chuẩn, hai người, tất định, thông tin đầy đủ. Mỗi lượt đặt một quân vào ô trống; P1 nối hàng đầu với hàng cuối, P2 nối cột đầu với cột cuối. Chỉ ô chung cạnh mới kề nhau; không bắt quân, không pass, không hòa. `max_plies` là giới hạn vận hành, không phải luật hòa. Mặc định bàn13×13, kết thúc muộn nhất sau170 hành động nếu dùng swap.

Sau nước đầu, P2 có thể dùng `swap`: quân P1 tại `(r,c)` được thay bằng quân P2 tại `(c,r)`, sau đó P1 đi. Đây là cách **swap pieces** tương đương đổi màu/đổi cạnh, giữ cố định danh tính hai người cho reward/replay. Ludii thực hiện đổi người điều khiển màu; oracle ánh xạ lại cả hình học, màu, mover và ranking. `Hex.lud` là bản nguyên gốc lấy từ Ludii1.3.14, tùy chọn Standard / Swap On; không dùng Misere. [Nguồn](SOURCES.md).

`rules.Board` hỗ trợ bàn2..19; adapter HGNN nhận bàn2..13 trên169 node cố định. Bàn nhỏ đặt tại `(row*13+column)`, node đệm có feature0 và không thuộc hyperedge cố định hoặc action hợp lệ. Feature `active_cell` và `board_size` phân biệt kích thước. Lõi vẫn pooling trên169 node; đây là biểu diễn padding có chủ đích, không tuyên bố bất biến theo kích thước.

- `X[169,16]`: quân, lượt, tọa độ, bốn cạnh đích, láng giềng hai bên, swap, nước cuối, active mask, kích thước.
- `H[169,E]`: lân cận sáu hướng, hàng/cột, thành phần liên thông quân cùng màu; không chứa nước mục tiêu hoặc đánh giá nguồn.
- Tối đa170 action:169 tọa độ và `swap`. Policy chỉ chấm ứng viên hợp lệ, với8 đặc trưng. Placement dùng global source và node đích; swap dùng hai endpoint global. Các ô đệm không được chọn.
- Snapshot giữ root, lịch sử và quyền swap. Checkpoint có game, phiên bản biểu diễn, tên feature; từ chối checkpoint khác môn. Evolved topology mặc định tắt như lõi hiện có.

## Dữ liệu supervised

Đã tải khoảng **4,91 MB corpus gốc** vào [Data/Hex](../Data/Hex/README.md), chưa tính tài liệu nguồn:

| Nguồn | Đã tải | Dùng cho mẫu hiện tại |
|---|---:|---:|
| Matthew Seymour |500 puzzle +4 tutorial, JS3,11 MB |2 puzzle bàn4×4 đầy đủ, lời giải3 và7 ply |
| NeuroHex/Wolve |10.985 ván13×13, DAT1,80 MB |64 ván engine; toàn bộ10.985 ván đã replay hợp luật và có kết nối thắng |
| Little Golem |Endpoint cũ trả410; mirror không lấy được ván |0 ván người |

Các puzzle còn lại có ô thiếu, cạnh đích bị cắt hoặc kết nối ảo; loader không diễn giải chúng như bàn chuẩn. `puzzles.py` đọc literal dữ liệu mà không chạy JS; chọn một nhánh ngắn nhất được nguồn đánh dấu thành công, bỏ nhánh `loss=t`. Hai nhánh được dùng cũng kết thúc bằng kết nối thắng thật. Value puzzle để `None`; ván Wolve dùng người thắng đã kiểm tra tại bàn cuối. **Wolve là dữ liệu máy, không phải human-vs-human.**

Mẫu hiện có:111 segments,533 hàng policy. Chia theo toàn bộ nguồn ván/puzzle, lọc trùng board+turn+swap giữa các split; train416, validation52, test65 hàng. Có2 hàng puzzle train và4 validation; test hiện chỉ có đoạn cuối Wolve, không dùng để tuyên bố khả năng giải puzzle. Khai cuộc/đoạn cuối lấy đúng3 hoặc7 ply theo độ dài puzzle, không chồng nhau; prefix đầy đủ được giữ. “Đoạn cuối” nghĩa là cuối bản ghi.19 segment khai cuộc bị loại do trùng vị trí chéo split.

## Chạy từ gốc dự án

Chọn Python đã có PyTorch; môi trường đang dùng là `AI-Work/work/xiangqi-venv`. Không cần Java để train. Lệnh dưới đặt model/log trong AI-Work theo lựa chọn lưu trữ của người dùng.

```sh
python -m Hex.fetch_data                 # xác minh cache; tải lại đúng SHA nếu thiếu
python -m Hex.real_data --max-games 64 --export-rows Data/Hex/rows.jsonl
python -m Data.train --game Hex --epochs 10 --hidden-dim 64 \
  --output /LOCAL_HOME/Downloads/AI-Work/outputs/hex/supervised
python -m Hex.self_play --train --games 10 --max-plies 170 \
  --checkpoint /LOCAL_HOME/Downloads/AI-Work/outputs/hex/supervised/supervised_best.pt
python -m Hex.population --generations 1 --max-plies 170 \
  --dataset Data/Hex/rows.jsonl \
  --checkpoint /LOCAL_HOME/Downloads/AI-Work/outputs/hex/supervised/supervised_best.pt
python -m Hex.report_pipeline --dataset Data/Hex/rows.jsonl --epochs 10 --games 10
```

`--max-games 10985` mở rộng toàn corpus đã tải. `Hex.supervised` cũng nhận JSON/JSONL theo schema `game_id, observation, target, value`; `prepare` chia nguồn và kiểm tra rò vị trí. `Data.train` đọc trực tiếp segments và chọn checkpoint theo validation. Các nhãn policy là nước thực tế/lời giải nguồn; không gán chúng là tối ưu theo engine. `Hex.engine` cung cấp teacher negamax giới hạn độ sâu/số node, shortest-path heuristic; không phải MoHex. Chỉ gán value khi tìm thấy kết quả cưỡng bức ở độ sâu đã tìm, hết budget thì báo lỗi.

SAC dùng transition giữa hai lượt của **cùng người**, kết quả cuối theo danh tính cố định; chỉ ván hoàn tất được vào replay. `Hex.self_play --resume .../sac.pt --output ...` tải toàn learner và `replay.gz` nếu có. ESP dùng validation và lịch đối thủ/cả hai bên cân bằng; ván bị cắt khiến thế hệ bị từ chối. Tên `puzzle_accuracy` của lõi là độ chính xác toàn bộ nhóm nguồn validation, có thể gồm đoạn ván Wolve.

Notebook [pipeline.ipynb](pipeline.ipynb) chạy được từ gốc hoặc thư mục Hex, có preview SVG, nạp data, supervised, self-play/SAC và ví dụ ESP tùy chọn. Không tải/training khi import module.

## Kiểm tra

```sh
HEX_TEST_TMP=/LOCAL_HOME/Downloads/AI-Work/work/hex-tests \
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s Hex/tests -v
python -m Hex.ludii_oracle --size 13 --games 12 \
  --output /LOCAL_HOME/Downloads/AI-Work/outputs/hex/ludii.json
```

Oracle tùy chọn dùng `LudiiPythonAI/Ludii.jar` hiện có và dependency trong `requirements-oracle.txt`. JVM tmp/home đặt trong `AI-Work/work/hex-java`. Xem [kết quả thực chạy](VALIDATION.md).

## Cập nhật huấn luyện 10/11/2026

Lõi và adapter đã có ngân sách actor SAC sau warmup, node mask, tùy chọn chuẩn hóa HGNN và mutation sigma 0.01 kèm probe validation. Xem [cấu hình, log và tương thích checkpoint](../TRAINING_IMPROVEMENTS.md). Model mới mặc định `symmetric`/`masked`; checkpoint cũ giữ `mean`/`all`.

## Bộ metric đánh giá

Đã có validation CE/accuracy/value error, score W/D/L với đối thủ cố định và đổi bên, telemetry bước/thời gian/update, learning curve, zero-shot/fine-tune, AUC/ngưỡng và forgetting. Xem [giao thức và cách chạy](../METRICS.md).
