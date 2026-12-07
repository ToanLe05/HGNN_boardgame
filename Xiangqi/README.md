# Xiangqi — pipeline HGNN cờ tướng

Package dành riêng cho Xiangqi, dùng lại `hgnn_boardgame` như `Chess`. Chạy lệnh từ gốc dự án với Python 3.10+; không cần Java/Ludii. Notebook gốc `../Xiangqi.ipynb` được giữ nguyên; notebook mới `pipeline.ipynb` chỉ gọi các module đã tách.

## Cài và kiểm thử

```sh
python -m pip install -r Xiangqi/requirements.txt
python -m unittest discover -s Xiangqi/tests -v
```

Trên Mac đang mượn, môi trường đã dùng để xác minh nằm tại `/LOCAL_HOME/Downloads/AI-Work/work/xiangqi-venv`; pip cache ở `AI-Work/cache/pip`. Mã nguồn nằm trong repository hiện có theo yêu cầu. Các output mặc định nằm trong `Xiangqi/`; có thể truyền `--output /LOCAL_HOME/Downloads/AI-Work/outputs/xiangqi-run` để gom kết quả dễ dọn.

## Biểu diễn giống Chess

- 90 nút giao điểm; node = `rank*9+file`, gốc a1 phía Đỏ, hàng cuối i10. Quy ước pyffish là a1..i10, **khác a0..i9 của Pikafish**. FEN dùng `w` cho Đỏ, quân Đỏ viết hoa; loại quân `P N B A K R C` (tốt, mã, tượng, sĩ, tướng, xe, pháo).
- `X[90,26]`: 14 kênh quân/màu, ô trống, tọa độ, bên đến lượt, hai cung, nửa bàn, tốt qua sông, chiếu, đồng hồ không bắt quân, lặp thế và độ dài lịch sử. `FEATURE_NAMES` là hợp đồng thứ tự.
- `H[90,số_quân]`: mỗi quân một cạnh gồm nguồn và các đích hợp lệ khi giả định màu đó đến lượt; quân bất động giữ cạnh đơn. H khởi đầu `[90,32]`. Các cạnh hàng/cột/3×3 và typed-role của notebook không phải H mặc định, phù hợp cách xây H hiện hành của `Chess`.
- Ứng viên có `source[M]`, `target[M]`, `related[M,90]`, `features[M,8]`; thứ tự hàng khớp đúng danh sách nước. Footprint chứa đường xe/pháo, ngòi, chân mã, mắt tượng. Tám đặc trưng: bắt quân, chiếu, pháo, mã, tượng, tốt qua sông, lặp thế kế tiếp, đồng hồ kế tiếp.
- Dùng `GeneralBoardAgent`: logits `[M]`, value `[1]` theo bên đến lượt. ID 8100 chỉ phục vụ mã hóa nước, không là lớp đầu ra cố định. Không dùng checkpoint Chess.

`Board` giữ root FEN và lịch sử, kiểm tra nước trước khi gọi native engine; dùng `push`, `copy`, `snapshot`, `restore`, không sửa trực tiếp `moves` hay `root_fen`. Tensor lịch sử là bản tóm tắt, không phải trạng thái Markov đầy đủ của mọi tình huống trường tróc. `session.H` là H khởi đầu; môi trường, supervised và replay dựng H theo vị trí thực. Cache tensor replay tối đa 256 quan sát trong RAM. Tránh gọi pyffish đồng thời từ nhiều thread vì backend có trạng thái cấu hình chung.

## Dữ liệu → supervised

Đầu vào JSON array hoặc JSONL, một dòng/vị trí:

```json
{"game_id":"source-game-001","fen":"rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1","moves":[],"target":"h3h10","value":0.2,"source":"ghi nguồn và giấy phép thực tế"}
```

`target` phải hợp lệ, `value` trong [-1,1] theo bên đến lượt. Nhãn có thể từ ván người chơi hoặc engine. Nếu dùng kết quả ván, đổi dấu kết quả theo màu đang đi; không tự gán value 0 cho vị trí chưa có nhãn. `prepare` giữ metadata, băm nguồn SHA-256 và chia 70/15/15 theo nhóm ván. Các ván chứa cùng placement+bên đi được gom cùng nhóm để chặn transposition leakage. Cần ít nhất ba nhóm độc lập; dữ liệu mở đầu trùng nhau nhiều có thể cần chọn các vị trí sâu hơn.

```sh
python -m Xiangqi.supervised --prepare /path/source.json --dataset Xiangqi/data/dataset.json
python -m Xiangqi.supervised --dataset Xiangqi/data/dataset.json --train --epochs 50 --output Xiangqi/baseline
```

Cross-entropy policy + 0.5 MSE value, chọn checkpoint theo validation cross-entropy, test sau chọn. Không đưa teacher score vào đặc trưng mạng. Dữ liệu mẫu `data/smoke_source.json` gồm **6 thế nhân tạo kết thúc sau một nước**, chỉ để thử đường chạy, không dùng làm bằng chứng sức mạnh:

```sh
python -m Xiangqi.supervised --prepare Xiangqi/data/smoke_source.json --dataset Xiangqi/data/smoke_dataset.json
python -m Xiangqi.supervised --train --dataset Xiangqi/data/smoke_dataset.json --epochs 2 --output Xiangqi/smoke_baseline
```

Có adapter teacher UCI tùy chọn, cần executable Fairy-Stockfish hoặc Pikafish do bạn cung cấp:

```sh
python -m Xiangqi.engine --engine /path/to/pikafish --positions /path/positions.json --output Xiangqi/data/labelled.json --nodes 5000
```

`positions.json` có `game_id`, `fen`, `moves`, metadata; teacher thêm target, tanh(cp/600) hoặc ±1 khi báo mate. Teacher phân tích **FEN hiện tại**, không lịch sử; không dùng nhãn này để đánh giá tranh chấp lặp thế. Adapter xử lý khác biệt rank khi đọc bestmove. Chưa kiểm chứng trực tiếp với binary engine trên Mac này; có kiểm thử giao thức trả nhãn và chuyển tọa độ.

## Self-play và replay SAC

```sh
python -m Xiangqi.self_play --checkpoint Xiangqi/baseline/supervised_best.pt --games 10 --train --output Xiangqi/rl_run
python -m Xiangqi.self_play --resume Xiangqi/rl_run/sac.pt --games 10 --train --output Xiangqi/rl_run
```

Hai bên dùng cùng actor; lấy mẫu chính sách nhiệt độ 1. Mỗi transition nối đến lượt kế tiếp **của cùng bên**, thường qua hai ply; gamma tính theo lượt người chơi. Reward kết quả ±1/0 ở transition cuối của từng bên. Nhờ đó target SAC lõi dùng dấu cộng mà vẫn đúng góc nhìn. Chỉ học từ ván hoàn tất; 32 update đầu làm ấm critic, sau đó actor mới cập nhật, như lõi hiện hành. Replay gồm root FEN+lịch sử, không lưu graph autograd. File `sac.pt` chứa actor/reference/critics/targets/optimizers/RNG; `replay.gz` lưu riêng, cần giữ cùng nhau khi resume. Actor export `actor.pt` dùng cho inference/ESP. Resume được kiểm tra ở ranh giới ván, không hỗ trợ khôi phục giữa ván.

## ESP theo mô-đun

```sh
python -m Xiangqi.population --checkpoint Xiangqi/baseline/supervised_best.pt --dataset Xiangqi/data/dataset.json --generations 2 --output Xiangqi/population_run
```

Dùng `hgnn_boardgame.population.ModuleESP`: một genome HGNN và từng lớp Linear của policy/value, fitness = alpha × độ chính xác toàn bộ nhãn trong mỗi nhóm `game_id` validation + (1-alpha) × wins/games. Có thể dùng game_id của từng puzzle, hoặc chuỗi nhãn tham chiếu; chỉ gọi là giải trọn puzzle khi dữ liệu thực sự chứa đầy đủ lời giải. Lịch đấu cân bằng hai màu, giữ top-k, archive và resume `--resume population.pt`. Trong schema lõi, `white_games` ứng với Đỏ. Mặc định 20 collaborators, 100 ván/agent; dùng Python `TrainingConfig` để tùy chỉnh cấu hình quần thể. Test không dùng cho fitness. Incidence evolution là tùy chọn của lõi, mặc định không bật.

## Pipeline và báo cáo

```sh
python -m Xiangqi.report_pipeline --dataset Xiangqi/data/dataset.json --epochs 50 --games 10 --output Xiangqi/report_run
```

Chạy supervised → replay SAC → lưu actor/SAC/replay và báo cáo JSON. Trong đường này, test được giữ đến sau giai đoạn RL, rồi đánh giá actor cuối một lần; không dùng test để chọn epoch hay fitness. ESP chạy riêng bằng CLI ở trên. Chưa có corpus Xiangqi thật hoặc trọng số đã huấn luyện dài hạn đi kèm. Kiểm thử xác minh pipeline, không phải benchmark sức mạnh chơi cờ.

Xem [nguồn luật và phạm vi phân xử](SOURCES.md), [kết quả xác minh](VALIDATION.md).


## Dữ liệu Internet dùng cho supervised

Mẫu dữ liệu thật và hướng dẫn nằm ở [Data/Xiangqi/README.md](../Data/Xiangqi/README.md). Bộ nạp riêng là [real_data.py](real_data.py), dùng `build(...)` và `load_rows(...)`; dữ liệu được cắt theo độ dài puzzle, giữ lịch sử và chia theo ván. Dùng `python -m Data.train --game Xiangqi --output PATH` để train cả puzzle, khai cuộc và đoạn cuối, hoặc xem Data/README.md để xuất rows.

## Cập nhật huấn luyện 10/11/2026

Lõi và adapter đã có ngân sách actor SAC sau warmup, node mask, tùy chọn chuẩn hóa HGNN và mutation sigma 0.01 kèm probe validation. Xem [cấu hình, log và tương thích checkpoint](../TRAINING_IMPROVEMENTS.md). Model mới mặc định `symmetric`/`masked`; checkpoint cũ giữ `mean`/`all`.

## Bộ metric đánh giá

Đã có validation CE/accuracy/value error, score W/D/L với đối thủ cố định và đổi bên, telemetry bước/thời gian/update, learning curve, zero-shot/fine-tune, AUC/ngưỡng và forgetting. Xem [giao thức và cách chạy](../METRICS.md).
