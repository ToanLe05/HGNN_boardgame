# Score Four — pipeline HGNN

Package riêng dùng lại Agent và các bước của Chess: biểu diễn → supervised → self-play/replay SAC → ESP → checkpoint/báo cáo. [Notebook](pipeline.ipynb), [nguồn](SOURCES.md), [xác minh](VALIDATION.md).

## Luật đã chọn

Score Four tiêu chuẩn4×4×4, có trọng lực:16 cột, mỗi cột cao tối đa4 quân. Hai người luân phiên chọn cột chưa đầy; quân rơi vào ô trống thấp nhất. Người đầu tiên tạo đường thẳng4 quân cùng màu thắng. Có76 đường:48 theo trục,24 chéo mặt phẳng,4 chéo không gian. Bàn đầy không có đường thắng là hòa.

Không dùng Qubic không trọng lực, Connect Four2D, biến thể bắt quân hoặc tính tổng nhiều hàng thắng. `max_plies` là giới hạn vận hành; hết giới hạn chưa kết thúc thì không gán hòa và không đưa vào replay. Tối đa64 action cho một ván.

Luật và stack đã đối chiếu với game Score Four chính thức trong Ludii1.3.14. Bản nguyên gốc giữ tại `Score Four.lud`. Ludii xử lý bàn đầy không có hàng thắng bằng hai **forced pass** nội bộ; adapter gộp bước không có lựa chọn này thành hòa ngay khi ô thứ64 được đặt. Không thêm pass làm action policy. Oracle kiểm riêng ván hòa64 ply và ranking1.5/1.5.

## Biểu diễn và thuật toán

- 64 node: `site=z*16+y*4+x`, z=0 là đáy. Snapshot chứa root và lịch sử cột; từ chối quân lơ lửng hoặc hai người cùng có đường thắng. Root setup không tự chứng nhận lịch sử trước đó; loader book kiểm thêm số quân/lượt.
- `X[64,14]`: rỗng/quân, lượt, x/y/z, chiều cao cột, ô có thể rơi, số đường đi qua, quân cùng/khác bên trên các đường liên quan, tỷ lệ ô đã chiếm và cột vừa đi.
- `H[64,76]`: mỗi đường thắng là một hyperedge. Không đưa target hoặc điểm engine vào đầu vào.
- 16 action cố định, tên cột `a1..d4`. Mạng chỉ chấm ứng viên hợp lệ; target endpoint là **ô rơi thật**, source global, footprint là hợp các đường qua ô đó;7 action features. Không chọn trực tiếp độ cao.
- Cùng lõi HGNN, DNN policy/value, replay discrete SAC và ModuleESP như các adapter hiện có. Evolved topology mặc định tắt. Checkpoint có game/representation/feature metadata, từ chối trọng số của môn khác; loader transactional.

SAC dùng transition giữa hai lượt của **cùng người**, reward kết quả cuối theo người đó. Chỉ ván hoàn tất đi vào replay, gồm hòa thật. ESP dùng validation và lịch mỗi cặp ở cả hai bên; ván bị cắt khiến thế hệ không được commit. Trường `puzzle_accuracy` là tên giao thức lõi; tại đây nó đo khớp recommendation validation, không phải puzzle giải được.

## Dữ liệu supervised

Đã tải [opening book T11retsujitu/ScoreFourAI](https://github.com/T11retsujitu/ScoreFourAI/blob/6c5634fe5cca4b4702519f413783d453408d7ae0/data/opening_book.json) vào [Data/ScoreFour](../Data/ScoreFour/README.md):1.221 thế,49.567 byte corpus gốc;99.534 byte nếu tính mã/tài liệu tham chiếu. Giữ nguyên byte, URL, commit và SHA256. Không thêm dữ liệu sinh để tăng dung lượng.

Book có format `score-four-opening-book/2`: canonical128-bit key → `[best_column, score, depth, ply]`. Hai bitboard dùng P1 ở64 bit cao, P2 ở64 bit thấp; tọa độ giống adapter. Bộ nạp tự viết, không thực thi Python đã tải. Kiểm overlap, gravity, số quân, ply/lượt, chưa terminal, D4 canonical và target hợp lệ.

Loại345 mục depth=0. Còn **876 mẫu analysis**, tất cả có depth10/14/16 và ply0..9. Target là đề xuất engine tìm kiếm hữu hạn; **value=None**, điểm thô chỉ nằm trong metadata. Đây là dữ liệu máy phân tích khai cuộc, không phải ván người hoặc chứng minh nước tối ưu.

|Tập |Mẫu policy |
|---|---:|
|Train |613 |
|Validation |131 |
|Test |132 |

Chia theo canonical D4 position và kiểm không trùng đối xứng giữa các split. Đây là **held-out positions từ một book**, không phải held-out ván hoặc book độc lập; các thế có quan hệ khai cuộc. Mỗi segment chứa đúng một recommendation. Nguồn chỉ có bitboard, không có lịch sử ván gốc, nên không dựng giả prefix hay cửa sổ cuối ván. Chưa tìm thấy corpus human-vs-human hoặc puzzle có solution tải được trong lượt này.

`Data.train` nhận kind `analysis`; `ScoreFour.supervised` cũng nhận JSON/JSONL chuẩn `game_id, observation, target, value`. Trong schema chung, `game_id` của book thực chất là id thế canonical. `prepare` và `validate_splits` kiểm cả đối xứng D4, không chỉ bitboard giống hệt.

## Chạy từ gốc repository

Python có PyTorch/NumPy là đủ; Java chỉ dùng cho oracle tùy chọn. Môi trường đã dùng là `AI-Work/work/xiangqi-venv`. Model/log mặc định ở AI-Work theo lựa chọn lưu trữ của người dùng.

```sh
python -m ScoreFour.fetch_data
python -m ScoreFour.real_data --min-depth 1 --export-rows Data/ScoreFour/rows.jsonl
python -m Data.train --game ScoreFour --epochs 10 --hidden-dim 64 \
  --output /LOCAL_HOME/Downloads/AI-Work/outputs/score-four/supervised
python -m ScoreFour.self_play --train --games 10 --max-plies 64 \
  --checkpoint /LOCAL_HOME/Downloads/AI-Work/outputs/score-four/supervised/supervised_best.pt
python -m ScoreFour.population --generations 1 --max-plies 64 \
  --dataset Data/ScoreFour/rows.jsonl \
  --checkpoint /LOCAL_HOME/Downloads/AI-Work/outputs/score-four/supervised/supervised_best.pt
python -m ScoreFour.report_pipeline --dataset Data/ScoreFour/rows.jsonl --epochs 10 --games 10
```

`ScoreFour.self_play --resume .../sac.pt --output ...` tải toàn learner và `replay.gz` nếu có. Notebook chạy được từ gốc hoặc ScoreFour, gồm layer preview, data, supervised, self-play/SAC và ESP tùy chọn. Import module không tự tải, train hay khởi động JVM.

`ScoreFour.engine` cung cấp teacher negamax giới hạn depth/nodes với line-potential heuristic; chỉ phát value khi thấy kết quả cưỡng bức trong độ sâu tìm, không biến điểm heuristic thành xác suất thắng. Hết budget báo lỗi, không trả nhãn dở dang. Không gắn dữ liệu do teacher này sinh thành corpus tải từ Internet.

```sh
SCORE_FOUR_TEST_TMP=/LOCAL_HOME/Downloads/AI-Work/work/score-four-tests \
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s ScoreFour/tests -v
python -m ScoreFour.ludii_oracle --games 100 --draw-fixture \
  --output /LOCAL_HOME/Downloads/AI-Work/outputs/score-four/ludii.json
```

`requirements-oracle.txt`/`requirements-notebook.txt` cho các bước tùy chọn. Không cần cài/chạy engine của nguồn opening book để train.

## Cập nhật huấn luyện 10/11/2026

Lõi và adapter đã có ngân sách actor SAC sau warmup, node mask, tùy chọn chuẩn hóa HGNN và mutation sigma 0.01 kèm probe validation. Xem [cấu hình, log và tương thích checkpoint](../TRAINING_IMPROVEMENTS.md). Model mới mặc định `symmetric`/`masked`; checkpoint cũ giữ `mean`/`all`.

## Bộ metric đánh giá

Đã có validation CE/accuracy/value error, score W/D/L với đối thủ cố định và đổi bên, telemetry bước/thời gian/update, learning curve, zero-shot/fine-tune, AUC/ngưỡng và forgetting. Xem [giao thức và cách chạy](../METRICS.md).
