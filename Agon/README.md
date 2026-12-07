# Agon — pipeline trong thư mục Agon

Package dành riêng cho **Agon / Queen's Guard**, tham khảo `../Agon.ipynb`. Mã nguồn, API, CLI và tài liệu dùng thống nhất tên `Agon`.

Pipeline tái sử dụng `hgnn_boardgame`: môi trường/luật, encoder, hypergraph, shared candidate policy/value, supervised, search teacher, self-play/replay SAC, ESP, checkpoint, báo cáo và notebook có bàn SVG.

## Cài đặt và thử

Chạy từ gốc dự án với Python 3.10+:

```sh
python -m pip install -r Agon/requirements.txt
python -m unittest discover -s Agon/tests -v
python -m Agon.supervised --prepare Agon/data/smoke_source.json --dataset Agon/data/smoke_dataset.json
python -m Agon.report_pipeline --dataset Agon/data/smoke_dataset.json --epochs 2 --games 1 --max-plies 2 --output Agon/smoke_run
```

`smoke_source.json` là sáu thế nhân tạo thắng sau một nước với đủ 14 quân, chỉ để xác minh pipeline. Không coi số đo trên chúng là sức mạnh chơi cờ. Không có corpus thật hoặc trọng số đã học dài hạn đi kèm.

Mã game ở repository hiện có; venv dùng lại là `/LOCAL_HOME/Downloads/AI-Work/work/xiangqi-venv`. Cache pip ở `AI-Work/cache/pip`; artifact thử ở `AI-Work/outputs/agon-validation`. CLI mặc định ghi output trong `Agon/`, hoặc truyền `--output` và `--dataset` vào AI-Work. Java tùy chọn nằm trong venv qua `jdk4py`, không cài vào hệ thống; Java home/temp phục vụ oracle ở `AI-Work/work/agon-java`. Các vị trí đã ghi vào `AI-Work/LOCATIONS.md`.

## Luật và biểu diễn

Xem [nguồn và bộ luật chọn](SOURCES.md) để hiểu khác biệt giữa các bản Agon. Điểm quan trọng: quân bị kẹp **vẫn ở trên bàn với một captured flag**, và lượt trả quân là hành động bắt buộc có ưu tiên hậu. Không tự suy từ hình học rồi bỏ flag. Rule ID: `agon-ludii-1.3.14-fixed-v1`.

| Thành phần | Hợp đồng |
| --- | --- |
| Topology | 91 ô, tọa độ axial nguyên radius 5, 6 hướng chính xác; không dùng tolerance khoảng cách centroid. Thứ tự site khớp Ludii: hàng dưới lên trên, trái sang phải; ngai site 45. |
| Piece IDs | 0 trống, 1 lính P1, 2 lính P2, 3 hậu P1, 4 hậu P2. P1=True, P2=False; mỗi bên luôn giữ sáu lính/một hậu. |
| X | `[91,21]`: one-hot quân, lượt, xy, vòng, ngai, captured flag, lân cận mình/địch, pha trả quân/ưu tiên hậu, vòng trong/ngoài, số lần lặp, lịch sử, nguồn/đích nước cuối. `FEATURE_NAMES` khóa thứ tự. |
| H | 91 hex-star tĩnh (ô+6 láng giềng ở trong bàn) và một hyperedge di chuyển/trả quân cho mỗi quân. H `[91,105]`; quân bất động có cạnh đơn. Cạnh động xét cả hai bên với flags/priority tương ứng. |
| Candidates | `source[M]`, `target[M]`, `related[M,91]`, `features[M,13]`. Footprint gồm nguồn/đích, lân cận và các ô kiểm tra kẹp. Nước trả quân không có đường đi qua các ô giữa. |
| Action features | hậu/lính, trả quân/trả hậu, thay đổi vòng, số bắt mới, bắt hậu, nguồn đã bị bắt, ngai/vòng ngoài, thắng/thua ngay và lặp thế kế tiếp. Không chứa teacher score. |
| Mạng | GeneralBoardAgent chung: logits `[M]`, value `[1]` theo bên đến lượt. Không dùng mạng typed-role riêng trong notebook. |

Nước chuẩn có dạng chuỗi `source:target`, ví dụ `3:9`. Action ID `source*91+target` chỉ dùng lưu/giải mã, không là lớp output cố định 8.281. Các ID ô nguồn=đích không hợp lệ. Không có pass hoặc claim trong action space.

`Board.snapshot()` giữ root pieces/flags/bên đi và toàn bộ lịch sử. `restore()` replay kiểm tra luật; `position_key()` gồm pieces+flags+turn. Dùng `push`, `successor`, `copy`, không sửa thuộc tính Board trực tiếp. Cùng vị trí quân nhưng khác flags có thể khác tập hành động. Số lần lặp là đặc trưng và báo cáo, không kích hoạt hòa. Không có repeat penalty hoặc bias trong policy mặc định.

`session.H` là H thế đầu; observation dựng H theo trạng thái thực. Replay cache tối đa 128 observations trong RAM. Checkpoint riêng của Agon, từ chối metadata của game/representation khác.

## Dữ liệu và supervised

Dùng JSON array hoặc JSONL, một vị trí mỗi record:

```python
from Agon.rules import Board
row = {
    'game_id': 'source-game-001',
    'observation': Board().snapshot(),
    'target': '3:9',
    'value': None,
    'source': 'Ghi nguồn và giấy phép thực tế'
}
```

Nhãn target phải là nước hợp lệ; value trong [-1,1] theo bên đang đi, hoặc null cho policy-only. Không gán null thành hòa. JSON giữ metadata nguồn/nhãn; không có tự tải dataset từ Internet.

```sh
python -m Agon.supervised --prepare /path/source.json --dataset Agon/data/dataset.json
python -m Agon.supervised --train --dataset Agon/data/dataset.json --epochs 50 --output Agon/baseline
```

Chia 70/15/15 theo game_id với seed cố định. Vị trí pieces+flags+turn trùng khác split chỉ được giữ ở split ưu tiên train, validation, rồi test; manifest lưu source SHA-256 và số mẫu loại. Cần ít nhất ba game độc lập, mỗi split còn mẫu. Supervised dùng cross-entropy + 0.5 MSE cho mẫu có nhãn value, chọn checkpoint theo validation CE và chỉ test sau chọn.

## Teacher tìm kiếm

```sh
python -m Agon.engine --positions /path/positions.json --output Agon/data/teacher_labels.json --depth 2 --max-nodes 10000
```

Negamax alpha-beta có budget, thứ tự nước xác định; trạng thái terminal có score ±1000/0, leaf không terminal dùng heuristic tiến vào tâm và flags. Teacher score không là input mạng. Chỉ kết quả ±1000 được chứng minh trong độ sâu tìm kiếm mới tạo value ±1; còn lại null. Giá trị leaf 0 không được tự coi là hòa. Hết budget báo lỗi thay vì xuất nhãn chưa hoàn tất. Đây là teacher nhỏ để sinh nhãn thử/khởi động, chưa là engine mạnh hoặc lời giải toàn trò.

## Self-play và replay SAC

```sh
python -m Agon.self_play --checkpoint Agon/baseline/supervised_best.pt --games 10 --train --output Agon/rl_run
python -m Agon.self_play --resume Agon/rl_run/sac.pt --games 10 --train --output Agon/rl_run
```

Hai bên dùng cùng actor, lấy mẫu nhiệt độ 1. Transition nối tới lượt kế tiếp của **cùng người chơi**, tối đa hai quyết định, nên Bellman target lõi giữ đúng góc nhìn. Gamma tính theo lượt người chơi. Reward ±1/0 chỉ ở transition cuối của từng bên khi game hoàn tất theo luật. 32 update đầu làm ấm critic; sau đó actor học với frozen prior, như lõi chung.

Ván chạm max_plies chỉ ghi truncated, không result hòa, không vào replay và không tăng completed_games. Không áp dụng auxiliary repeat loss từ notebook cho ván chưa hoàn tất. File sac.pt lưu actor/reference/critics/targets/optimizers/RNG; replay.gz riêng, nên giữ cả hai khi resume ở ranh giới ván. actor.pt dùng inference/ESP.

## ESP và pipeline báo cáo

```sh
python -m Agon.population --checkpoint Agon/baseline/supervised_best.pt --dataset Agon/data/dataset.json --generations 2 --output Agon/population_run
python -m Agon.population --resume Agon/population_run/population.pt --dataset Agon/data/dataset.json --generations 1 --output Agon/population_run
python -m Agon.report_pipeline --dataset Agon/data/dataset.json --epochs 50 --games 10 --output Agon/report_run
```

ESP tái dùng ModuleESP, genome HGNN và từng Linear policy/value, giữ top-k, lịch đấu cân bằng hai bên, mở đầu ngẫu nhiên có seed dùng chung cho cặp đổi bên. Mặc định 20 collaborators và 100 ván/agent, chỉnh từ Python qua TrainingConfig. Schema lõi ghi white_games=P1, black_games=P2.

Fitness = alpha × tỷ lệ khớp toàn bộ nhãn trong mỗi nhóm game_id validation + (1-alpha) × wins/games. Không gọi là giải trọn puzzle nếu dữ liệu chỉ có một phần chuỗi. Test không tham gia fitness; generation có ván bị cắt bị từ chối, không ghi kết quả giả. Incidence evolution mặc định tắt.

Report pipeline chạy supervised → replay SAC → test actor cuối một lần; xuất report.json, actor.pt, sac.pt và replay.gz. ESP là đường riêng. Xem [notebook](pipeline.ipynb) và [xác minh](VALIDATION.md).

## Đối chiếu Ludii tùy chọn

Train/inference không cần Java. Để chạy lại oracle:

```sh
python -m pip install -r Agon/requirements-oracle.txt
python -m Agon.ludii_oracle --games 8 --plies 300 --output Agon/ludii_comparison.json
```

Dùng JAR sẵn có `LudiiPythonAI/Ludii.jar`, không tải lại. Có thể truyền `--jar` và `--jvm` hoặc biến AGON_JVM; JVM chỉ khởi động khi gọi oracle. Phần oracle mặc định sử dụng Java 25 từ jdk4py; không chạy chung nhiều JVM khác phiên bản trong cùng process. Sau khi sửa JAR/JVM, chạy process/kernel mới.


## Dữ liệu Internet dùng cho supervised

Mẫu dữ liệu thật và hướng dẫn nằm ở [Data/Agon/README.md](../Data/Agon/README.md). Bộ nạp riêng là [real_data.py](real_data.py), dùng `build(...)` và `load_rows(...)`; dữ liệu được cắt theo độ dài puzzle, giữ lịch sử và chia theo ván. Hiện chưa tìm được corpus Agon phù hợp; loader không tạo dữ liệu giả.

## Cập nhật huấn luyện 10/11/2026

Lõi và adapter đã có ngân sách actor SAC sau warmup, node mask, tùy chọn chuẩn hóa HGNN và mutation sigma 0.01 kèm probe validation. Xem [cấu hình, log và tương thích checkpoint](../TRAINING_IMPROVEMENTS.md). Model mới mặc định `symmetric`/`masked`; checkpoint cũ giữ `mean`/`all`.

## Bộ metric đánh giá

Đã có validation CE/accuracy/value error, score W/D/L với đối thủ cố định và đổi bên, telemetry bước/thời gian/update, learning curve, zero-shot/fine-tune, AUC/ngưỡng và forgetting. Xem [giao thức và cách chạy](../METRICS.md).
