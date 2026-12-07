# Shogi HGNN pipeline

Pipeline Shogi tiêu chuẩn 9×9, dùng cùng lõi `hgnn_boardgame` như Chess: luật → observation/candidates → HGNN policy/value → supervised → self-play/replay SAC → modular ESP → checkpoint/báo cáo. Tất cả adapter, tài liệu, kiểm thử và notebook đặc thù nằm trong `Shogi/`.

`../Shogi.ipynb` chỉ là tham khảo biểu diễn. File gốc hiện có JSON bị cắt giữa output; các mảng source còn nguyên được đọc để tham khảo và file được giữ nguyên. Notebook chạy mới là [pipeline.ipynb](pipeline.ipynb).

## Luật và giao thức

Dùng `pyffish==0.0.90` cho di chuyển, bắt/thả, phong, an toàn vua và lặp thế; bổ sung luật JSA 2025 ở biên adapter. [SOURCES.md](SOURCES.md) nêu nguồn và khác biệt giữa bộ luật.

- Đủ 8 loại quân cơ bản và 6 dạng phong; quân bị bắt trở về dạng chưa phong trong tay người bắt. Không thả quân đã phong. Phong tùy chọn khi đi vào/trong/ra 3 hàng đối phương; phong bắt buộc khi quân sẽ không còn nước đi.
- Cấm hai tốt chưa phong cùng cột, thả vào hàng chết, tự để vua bị chiếu và thả tốt chiếu hết ngay. Tốt đang trên bàn chiếu hết hoặc thả quân khác chiếu hết vẫn hợp lệ. Adapter lọc pawn-drop mate trước khi tạo candidates, vì backend này liệt kê nó rồi xử thua khi kết thúc.
- Lặp bốn lần xét bàn + cả hai tay + lượt. Chiếu liên tục gây lặp thì bên chiếu thua; lặp thông thường kết thúc episode trung tính.
- `declare_win`: vua trong vùng đối phương, không bị chiếu, ít nhất 10 quân khác vua của mình trong vùng đó, tổng điểm đủ 31. `declare_draw`: cùng điều kiện với 24–30 điểm. Điểm chỉ tính quân trong tay và quân của mình trong vùng đối phương; xe/tượng kể cả đã phong =5, quân khác =1, vua =0. Chỉ khai báo trước 500 ply. Không dùng ngưỡng FESA Sente28/Gote27.
- Đạt 500 ply thì vô thắng phụ; nếu tại mốc đó đang chiếu, tiếp tục đến khi bên đang chiếu ngừng chuỗi chiếu. Lưu bên chiếu đang kéo dài qua các lượt phòng thủ, không chấm dứt ngay sau nước né chiếu.

Trong thi đấu JSA, các trường hợp vô thắng phụ yêu cầu đổi bên đánh lại. Pipeline nghiên cứu ánh xạ **mỗi episode** đó thành reward 0, termination ghi rõ nguyên nhân; `1/2-1/2` là serialization trung tính, không phải kết quả hòa cuối cùng của cả match. Chưa mô phỏng đánh lại cả match, đồng hồ, đầu hàng do policy, trọng tài hay thỏa thuận trì hoãn/kết thúc. Actions sai luật bị từ chối, không đưa vào action space để học phạm luật. Kết quả đầu hàng có nguồn có thể nhập bằng external adjudication.

`max_plies` của rollout là giới hạn vận hành: ván chưa kết thúc trả `truncated=True`, không có kết quả, không vào replay, không được tính thành hòa. ESP từ chối generation có ván cắt ngắn.

## Biểu diễn

| Thành phần | Quy ước |
|---|---|
| Snapshot | root SFEN chuẩn + toàn bộ USI history + phiên bản biểu diễn |
| Bàn | nút 0–80; `9i=0`, `1a=80`, `5e=40` |
| Tay Sente/Gote | 81–87 / 88–94, thứ tự `P,L,N,S,G,B,R`; số lượng nằm trong features |
| `X` | `[95,43]`: 28 kênh quân hai màu + ô trống/tay/bàn, lượt, tọa độ, số quân tay, chiếu, vùng phong, lặp, ply, khai báo và bên chiếu kéo dài |
| `H` | `[95,E]`; một hyperedge cho mỗi quân bàn và 14 hand slots; ban đầu `[95,54]` |
| Candidates | `source[M], target[M], related[M,95], features[M,40]` |
| Action | USI `7g7f`, `2b3c+`, `P*5e`; khai báo là action toàn cục với endpoint `-1` |
| Output | logits `[M]` theo đúng thứ tự candidates; value `[1]` từ bên đang đi |

Hyperedge quân bàn nối nguồn với các đích di chuyển hợp lệ khi xét bên đó được đi; edge quân tay nối đúng loại/bên với các đích thả hợp lệ. Tay rỗng vẫn có singleton. Đây là biểu diễn hỗ trợ học; legality do rules adapter quyết định. Footprint action còn chứa đường đi và slot nhận quân bị bắt. Cùng ô đích nhưng khác loại quân thả hoặc phong là các action riêng.

SFEN dùng `b=Sente`, còn native engine dùng `w=Sente`; adapter chuyển rõ lượt, tọa độ, `P*`↔`P@`, bộ đếm và số lượng tay (`2P`↔`PP`). Tay được canonical hóa theo SFEN. Không truyền SFEN thẳng vào API FEN của pyffish. Snapshot giữ lịch sử để tính lặp và chuỗi chiếu; tạo `Board(current_sfen)` sẽ mất lịch sử. Với root SFEN đã vượt 500 ply, chỉ có thể khởi tạo chuỗi chiếu từ việc root đang chiếu; muốn phục hồi chính xác phải dùng root trước mốc và toàn bộ history.

## Cài và chạy

Chạy từ gốc dự án với Python/macOS phù hợp, không dùng `.venv` Windows đã có. Ví dụ lưu môi trường và artifact vào AI-Work:

```sh
WORK=/LOCAL_HOME/Downloads/AI-Work
export TMPDIR="$WORK/work" PIP_CACHE_DIR="$WORK/cache/pip" PYTHONDONTWRITEBYTECODE=1
python3 -m venv "$WORK/work/shogi-venv"
. "$WORK/work/shogi-venv/bin/activate"
python -m pip install -r Shogi/requirements.txt
python -m unittest discover -s Shogi/tests -v
```

Để dùng notebook, cài thêm `Shogi/requirements-notebook.txt` trong môi trường notebook/Jupyter đang dùng. Có thể đặt `IPYTHONDIR="$WORK/cache/ipython"` trước khi khởi chạy; pipeline không tự cài server Jupyter hoặc kernel toàn cục.

Đầu vào ván JSON/JSONL (dữ liệu do người dùng cung cấp, giữ source/license):

```json
{"game_id":"example","moves":["7g7f","3c3d"],"source":"your source","license":"your permission"}
```

`sfen` mặc định startpos. `result` tùy chọn là `sente`, `gote`, `no_result`; thiếu kết quả thì value=None. Nếu kết quả được ghi ở vị trí chưa terminal, cần `adjudicated:true` xác nhận kết quả bên ngoài, ví dụ đầu hàng. Không tự suy kết quả từ hết danh sách nước đi. Importer kiểm tra từng nước và mâu thuẫn với terminal. Nhập khai báo bằng `declare_win`/`declare_draw`; `win`/`draw` là alias trong file nhập, `draw` không phải token USI chuẩn.

```sh
python -m Shogi.records --input "$WORK/work/shogi-games.json" --output "$WORK/work/shogi-rows.json"
# Teacher nội bộ: policy từ tìm kiếm có giới hạn; value chỉ khi chứng minh được thắng/thua.
python -m Shogi.engine --positions "$WORK/work/shogi-rows.json" --output "$WORK/work/shogi-labelled.json" --depth 2 --max-nodes 10000
python -m Shogi.supervised --prepare "$WORK/work/shogi-labelled.json" --dataset "$WORK/work/shogi-dataset.json"
python -m Shogi.report_pipeline --dataset "$WORK/work/shogi-dataset.json" --output "$WORK/outputs/shogi-training" --epochs 50 --games 10 --max-plies 1000
python -m Shogi.self_play --checkpoint "$WORK/outputs/shogi-training/actor.pt" --output "$WORK/outputs/shogi-selfplay" --games 10 --train
python -m Shogi.self_play --resume "$WORK/outputs/shogi-selfplay/sac.pt" --output "$WORK/outputs/shogi-selfplay" --games 10 --train
python -m Shogi.population --checkpoint "$WORK/outputs/shogi-training/actor.pt" --dataset "$WORK/work/shogi-dataset.json" --output "$WORK/outputs/shogi-population" --generations 1
python -m Shogi.population --resume "$WORK/outputs/shogi-population/population.pt" --dataset "$WORK/work/shogi-dataset.json" --output "$WORK/outputs/shogi-population" --generations 1
```

Prepare cần ≥3 game_id độc lập, chia theo game và loại vị trí trùng chéo split (bàn + lượt + hai tay). Manifest chứa SHA256, seed và số lượng. Cả train/validation/test phải còn dữ liệu. Teacher_score không đi vào `X`, `H` hoặc action features. Teacher nội bộ không gán nhãn value từ heuristic; vượt ngân sách thì không xuất nhãn dở dang.

Teacher USI tùy chọn, không kèm binary hoặc dữ liệu đánh giá:

```sh
python -m Shogi.usi_engine --engine /absolute/path/to/usi-engine --positions "$WORK/work/shogi-rows.json" --output "$WORK/work/shogi-usi-labels.json" --nodes 5000
python -m pip install -r Shogi/requirements-oracle.txt
python -m Shogi.oracle --games 8 --max-plies 150
```

USI teacher gửi root SFEN + toàn bộ history, có timeout và dọn subprocess; bestmove phải hợp lệ tại adapter. Cần tự cấu hình engine tương thích JSA2025: engine khai báo thắng theo ngưỡng 27/28 sẽ bị từ chối khi sai luật. Chỉ dùng exact cp/mate principal variation, bỏ bound và MultiPV phụ; cp→tanh(cp/600) là nhãn teacher, không phải xác suất thắng đã hiệu chuẩn. Oracle chỉ xác minh nước đi/SFEN/check, không xác minh JSA declaration/500 ply.

SAC dùng transition từ lượt của một bên đến lượt kế tiếp của **cùng bên**; reward terminal tính theo bên đó. Actor warm start supervised, Q đôi, target Q đôi, reference prior và trạng thái optimizer/RNG/replay được lưu/khôi phục. Chỉ ván hoàn chỉnh vào replay. Checkpoint gắn game, rules version và tên features; checkpoint Chess không tương thích.

ESP dùng lớp ModuleESP chung: subpopulation theo module, ghép cộng tác, tournament cân bằng hai bên với opening cố định, mutation/burst, checkpoint resume. Accuracy đo theo toàn bộ nhãn trong từng game validation; fitness kết hợp accuracy và tỉ lệ thắng, neutral không cộng điểm thắng. Các field chung `white_games/black_games` tương ứng Sente/Gote. Test split chỉ được đánh giá ở bước báo cáo cuối, không dùng để chọn cá thể hay checkpoint.

Xem [VALIDATION.md](VALIDATION.md) để phân biệt kiểm tra kỹ thuật và chất lượng chơi. Chưa cung cấp corpus ván thực có license hoặc model đã huấn luyện dài; fixture synthetic không chứng minh sức cờ.


## Dữ liệu Internet dùng cho supervised

Mẫu dữ liệu thật và hướng dẫn nằm ở [Data/Shogi/README.md](../Data/Shogi/README.md). Bộ nạp riêng là [real_data.py](real_data.py), dùng `build(...)` và `load_rows(...)`; dữ liệu được cắt theo độ dài puzzle, giữ lịch sử và chia theo ván. Dùng `python -m Data.train --game Shogi --output PATH` để train cả puzzle, khai cuộc và đoạn cuối, hoặc xem Data/README.md để xuất rows.

## Cập nhật huấn luyện 10/11/2026

Lõi và adapter đã có ngân sách actor SAC sau warmup, node mask, tùy chọn chuẩn hóa HGNN và mutation sigma 0.01 kèm probe validation. Xem [cấu hình, log và tương thích checkpoint](../TRAINING_IMPROVEMENTS.md). Model mới mặc định `symmetric`/`masked`; checkpoint cũ giữ `mean`/`all`.

## Bộ metric đánh giá

Đã có validation CE/accuracy/value error, score W/D/L với đối thủ cố định và đổi bên, telemetry bước/thời gian/update, learning curve, zero-shot/fine-tune, AUC/ngưỡng và forgetting. Xem [giao thức và cách chạy](../METRICS.md).
