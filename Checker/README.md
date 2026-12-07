# Checker — English Draughts 8×8

Pipeline cờ đam riêng trong `Checker/`, tham khảo `../Checker.ipynb`, tái sử dụng `hgnn_boardgame` như `Chess`. Bao gồm luật/môi trường, biểu diễn, supervised, PDN importer, search teacher, self-play/replay SAC, ESP, checkpoint, báo cáo, notebook và SVG replay. Không sửa notebook gốc hoặc mã lõi/game khác.

## Cài và chạy thử

Từ gốc dự án, Python 3.10+:

```sh
python -m pip install -r Checker/requirements.txt
python -m unittest discover -s Checker/tests -v
python -m Checker.supervised --prepare Checker/data/smoke_source.json --dataset Checker/data/smoke_dataset.json
python -m Checker.report_pipeline --dataset Checker/data/smoke_dataset.json --epochs 2 --games 1 --max-plies 2 --output Checker/smoke_run
```

Dữ liệu mẫu gồm 6 thế nhân tạo thắng sau một lượt; chỉ để xác minh đường chạy. Không có corpus thật/trọng số huấn luyện dài hạn hoặc benchmark sức mạnh đi kèm. Teacher và supervised không tự tải dữ liệu Internet.

Trên Mac đang mượn, dùng lại venv `/LOCAL_HOME/Downloads/AI-Work/work/xiangqi-venv`. Cache ở `AI-Work/cache/pip`, artifact thử ở `AI-Work/outputs/checker-validation`. Các CLI mặc định ghi vào `Checker/`; truyền `--output`/`--dataset` vào AI-Work để dễ dọn. Java chỉ là dependency oracle tùy chọn, dùng runtime đã có trong venv; home/temp ở `AI-Work/work/checker-java`. Các vị trí được ghi vào `AI-Work/LOCATIONS.md`.

## Luật, đơn vị lượt và thông tin lịch sử

Dùng English Draughts theo nguồn WCDF, cùng biến thể mà notebook nạp. Xem [nguồn và giao thức](SOURCES.md). Một action bao gồm một nước yên hoặc **toàn bộ chuỗi nhảy bắt**. Phong vua kết thúc lượt; không tiếp tục nhảy bằng vua vừa phong. Mọi bên luân phiên sau action, nên replay SAC không nhầm bước nhảy nối tiếp với lượt đối phương.

Hòa tự động ở thế lặp thực tế thứ ba hoặc 80 lượt liên tiếp chỉ đi vua không bắt. Đây là cơ chế máy tương ứng điều kiện hòa 40 nước mỗi bên; khác quy trình claim/trọng tài và thế lặp dự kiến của WCDF. Không có action claim/offer/resign/pass. `max_plies` chỉ là cutoff; ván bị cắt ghi truncated/result null, không vào replay, không tăng completed_games. Từ chối cả generation ESP nếu có ván fitness bị cắt.

`Board` giữ root, toàn bộ full-turn paths, quiet_clock và bảng đếm thế. Snapshot giữ root+lịch sử và rule ID; restore kiểm tra nước để tái lập chính xác lịch sử. Cùng placement/bên đi nhưng khác clock/count có thể khác kết quả. Tensor là bản tóm tắt, không khẳng định đủ lịch sử cho mọi tương lai. Dùng push/copy/successor, không sửa thuộc tính trực tiếp.

## Biểu diễn và action không va chạm

| Thành phần | Hợp đồng |
| --- | --- |
| Tọa độ | 64 site `row*8+column`, a1=0 ở góc dưới trái tối; 32 ô có row+column chẵn chơi được. P1 Đỏ/True đi lên (+row), P2 Trắng/False đi xuống. |
| Piece IDs | 0 trống, 1/2 man P1/P2, 3/4 king P1/P2; initial 12+12 quân, 7 lượt hợp lệ. |
| X | `[64,16]`: one-hot 5 loại, row/column, lượt P1, playable, crown rows, quiet_clock, repetition count, history length, last source/target. `FEATURE_NAMES` khóa thứ tự. |
| H | Một cạnh theo quân, nguồn + tất cả landing/captured cells trong các full turns hợp lệ của quân đó, xét mỗi bên giả định đến lượt. Quân bất động giữ cạnh đơn. H thế đầu `[64,24]`; không dùng H typed-role tĩnh `[64,172]` của notebook làm mặc định. |
| Candidates | source[M], target[M], related[M,64], features[M,36]; footprint gồm toàn bộ đường nhảy và quân bị bắt. Thứ tự hàng đúng danh sách full turns. |
| Action features | 10 đặc trưng (capture, số bắt, vua, promotion, bắt vua, độ dài, thắng/hòa ngay, clock/count kế tiếp), cộng 13 slot row/column theo thứ tự đường đi, padding -1. |
| Agent | GeneralBoardAgent chung, logits[M], value[1] theo bên đang đi. Không có lớp 4.096 logits chỉ dựa đầu/cuối. |

Nước chuẩn là chuỗi tọa độ như `a3:c5:e7`. `move_to_action` trả tuple site của **toàn bộ path**; `action_to_move` đảo lại. Không dùng integer from*64+to: vua có thể quay về ô đầu qua hai đường bắt khác nhau với cùng tập quân bị bắt. Các slot đường đi bảo toàn thứ tự để policy còn phân biệt được các ứng viên đó, kể cả khi source/target/related trùng nhau.

`session.H` là H khởi đầu; observation/supervised/replay dựng lại H theo trạng thái. Topology động tuân bắt bắt buộc toàn bàn; quân chỉ đi yên bị chặn khi bên đó có capture. Replay cache tối đa 128 quan sát trong RAM. Checkpoint khóa game/representation/danh sách đặc trưng; không nạp trọng số Chess/Agon/Go/Xiangqi.

## Dữ liệu JSON và PDN

```python
from Checker.rules import Board
row = {
    'game_id': 'source-game-001',
    'observation': Board().snapshot(),
    'target': 'a3:b4',
    'value': None,
    'source': 'Ghi nguồn và giấy phép thực tế'
}
```

JSON array/JSONL cần target hợp lệ, value [-1,1] theo bên đến lượt hoặc null cho policy-only. Không coi null là hòa. Prepare chia theo game_id 70/15/15, seed cố định, bỏ vị trí trùng khác split theo ưu tiên train/validation/test và ghi SHA-256/manifest. Cần ít nhất ba game độc lập với các vị trí riêng còn lại sau lọc.

```sh
python -m Checker.pdn --input /path/to/local_pdn_directory --output Checker/data/source.json
python -m Checker.supervised --prepare Checker/data/source.json --dataset Checker/data/dataset.json
python -m Checker.supervised --train --dataset Checker/data/dataset.json --epochs 50 --output Checker/baseline
```

PDN importer nhận GameType 21 (English), mặc định numeric `21,B,8,8,N1,0`; P1 được gọi Black trong PDN. Số 1 ở g1, đánh từ phải sang trái trên các hàng P1 (1..12 là quân đầu của P1). Nhận tags, comments, NAG, move numbers, collection nhiều game và biến thể lồng; chỉ lấy main line. Đường x đầu-cuối chỉ được mở rộng nếu có đúng một full path hợp lệ; nếu mơ hồ yêu cầu ghi toàn bộ landing sequence. Mọi lượt đều được replay kiểm tra luật.

Đây là tập con PDN rõ phạm vi, không parser PDN 3.0 đầy đủ: từ chối FEN/setup, notation orientation khác, malformed hoặc token không hỗ trợ. Custom roots dùng JSON schema. Kết quả được ghi trong record cung cấp nhãn outcome, kể cả ván kết thúc bằng resign/agreement; giữ metadata nguồn để không nhầm với terminal tự động của môi trường. Nếu chuỗi thật sự kết thúc theo pipeline thì result phải khớp. Kết quả `*` không tạo value label. File sample `data/smoke_record.pdn` chỉ thử parser.

Supervised dùng cross-entropy + 0.5 MSE với mẫu có nhãn value; chọn epoch theo validation CE, test sau chọn. Không lấy teacher score làm feature. Không dùng test để sửa nhãn hoặc chọn model.

## Teacher tìm kiếm

```sh
python -m Checker.engine --positions /path/positions.json --output Checker/data/teacher_labels.json --depth 2 --max-nodes 10000
```

Negamax alpha-beta có budget, xét full turns; terminal ±1000/0, leaf heuristic dựa material/man progress. Chỉ chứng minh ±1000 trong độ sâu đã xét mới xuất value ±1; heuristic và số 0 chưa chứng minh để null. Hết budget báo lỗi, không xuất nhãn dở. Đây là engine nhỏ phục vụ pipeline, không phải engine mạnh hay tablebase. Model được học từ nhãn, không nhận điểm heuristic làm input.

## Self-play, SAC và resume

```sh
python -m Checker.self_play --checkpoint Checker/baseline/supervised_best.pt --games 10 --train --output Checker/rl_run
python -m Checker.self_play --resume Checker/rl_run/sac.pt --games 10 --train --output Checker/rl_run
```

Hai bên dùng cùng actor, nhiệt độ 1. Transition nối đến lượt tiếp của **cùng bên**, thường qua hai full turns; gamma tính theo lượt người chơi. Reward ±1/0 ở cuối ván cho từng bên. Replay chỉ nhận ván hoàn tất, xác minh history/next/terminal/reward. Không dùng replay cũ để REINFORCE. SAC lõi làm ấm critic 32 updates trước khi actor học với frozen prior.

actor.pt export dùng inference/ESP. sac.pt lưu actor/reference/critics/targets/optimizers/RNG; replay.gz lưu riêng, cần giữ cả hai để resume ở ranh giới ván. Replay trống sau toàn ván truncated vẫn resume được. Không resume giữa chuỗi nhảy hoặc giữa ván.

## ESP và báo cáo

```sh
python -m Checker.population --checkpoint Checker/baseline/supervised_best.pt --dataset Checker/data/dataset.json --generations 2 --output Checker/population_run
python -m Checker.population --resume Checker/population_run/population.pt --dataset Checker/data/dataset.json --generations 1 --output Checker/population_run
python -m Checker.report_pipeline --dataset Checker/data/dataset.json --epochs 50 --games 10 --output Checker/report_run
```

ESP dùng ModuleESP chung: genome HGNN và từng Linear policy/value, top-k, lịch đấu hai bên cân bằng và mở đầu có seed dùng chung khi đổi bên. Mặc định 20 collaborators, 100 ván/agent; tùy chỉnh bằng TrainingConfig từ Python. Schema lõi white_games=P1, black_games=P2, chỉ là nhãn field nội bộ.

Fitness = alpha × tỷ lệ khớp toàn bộ nhãn còn giữ trong mỗi validation game_id + (1-alpha) × wins/games. Khớp record không tự chứng minh nước tối ưu/giải toàn puzzle. Test không tham gia fitness. Generation có truncation không commit; incidence evolution tắt mặc định.

Report chạy supervised → replay SAC → test actor cuối một lần; xuất report.json, actor.pt, sac.pt, replay.gz. ESP là đường riêng. [Notebook mới](pipeline.ipynb) có ví dụ chuỗi nhiều nhảy và bàn SVG; [xác minh](VALIDATION.md) ghi phép thử và giới hạn.

## Oracle Ludii tùy chọn

```sh
python -m pip install -r Checker/requirements-oracle.txt
python -m Checker.ludii_oracle --games 8 --plies 300 --output Checker/ludii_comparison.json
```

Sử dụng JAR đã có, Java portable qua jdk4py, không cần Java để train/inference. Có thể truyền --jar/--jvm hoặc CHECKER_JVM. JVM chỉ khởi động khi gọi oracle; chạy process mới nếu đổi JAR/JVM. Oracle ghép từng hop Ludii thành full turn và chỉ đối chiếu luật di chuyển/phong vua/thắng. Hòa 3/80 thuộc giao thức pipeline, không có trong resource Ludii được dùng.


## Dữ liệu Internet dùng cho supervised

Mẫu dữ liệu thật và hướng dẫn nằm ở [Data/Checker/README.md](../Data/Checker/README.md). Bộ nạp riêng là [real_data.py](real_data.py), dùng `build(...)` và `load_rows(...)`; dữ liệu được cắt theo độ dài puzzle, giữ lịch sử và chia theo ván. Dùng `python -m Data.train --game Checker --output PATH` để train cả puzzle, khai cuộc và đoạn cuối, hoặc xem Data/README.md để xuất rows.

## Cập nhật huấn luyện 10/11/2026

Lõi và adapter đã có ngân sách actor SAC sau warmup, node mask, tùy chọn chuẩn hóa HGNN và mutation sigma 0.01 kèm probe validation. Xem [cấu hình, log và tương thích checkpoint](../TRAINING_IMPROVEMENTS.md). Model mới mặc định `symmetric`/`masked`; checkpoint cũ giữ `mean`/`all`.

## Bộ metric đánh giá

Đã có validation CE/accuracy/value error, score W/D/L với đối thủ cố định và đổi bên, telemetry bước/thời gian/update, learning curve, zero-shot/fine-tune, AUC/ngưỡng và forgetting. Xem [giao thức và cách chạy](../METRICS.md).
