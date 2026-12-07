# Qubic — 4×4×4, đặt quân tự do

Package mới trong dự án; trước thay đổi chỉ có `Qubic.ipynb` tham khảo, không có adapter Qubic trong registry. Notebook gốc được giữ nguyên. `ScoreFour/` là trò có trọng lực, không phải Qubic.

Hai luật được đặt tên riêng:

| Variant | Luật thắng | Dữ liệu mặc định |
|---|---|---|
| `standard76` | 48 đường trục + 24 chéo phẳng + 4 chéo không gian | Dictionary Patashnik/Thompson, 2.929 nhãn phân tích |
| `ludii56` | 48 đường trục + 8 chéo trong tầng xy; bỏ chéo xuyên tầng | Chưa tìm được corpus công khai tương thích; cấu hình mẫu bật teacher cục bộ |

Mặc định package và `pipeline_config.json` là **Qubic tiêu chuẩn `standard76`** để dùng đúng corpus chiến lược công khai. Để chơi đúng biến thể tại link Ludii và notebook tham khảo, dùng `pipeline_ludii_config.json`. Đây là hai biến thể khác nhau, không coi kết quả nghiên cứu Qubic chuẩn là kết quả của Ludii56. [Nguồn luật](SOURCES.md).

Hai người luân phiên đặt quân vào **bất kỳ ô trống** trong 64 ô. Không có trọng lực, swap, bắt quân hoặc pass do người chơi chọn. Người đầu tiên hoàn thành một đường thắng kết thúc ván; bàn đầy không có đường thắng là hòa. Native adapter gộp hai forced-pass cuối của Ludii thành một terminal draw. `max_plies` nhỏ hơn độ dài ván chỉ gây truncation, không gán hòa/reward giả.

## Chạy toàn bộ pipeline

Từ gốc repository, chọn Python có dependency trong `Experiments/requirements.txt`. Môi trường đã dùng: `/LOCAL_HOME/Downloads/AI-Work/work/xiangqi-venv/bin/python`. Java chỉ cần nếu chạy oracle, không cần khi train.

```sh
python -m Qubic.run_pipeline --dry-run
python Qubic/run_pipeline.py --set supervised.max_epochs=30 --set evolution.generations=10
python -m Qubic.run_pipeline --config Qubic/pipeline_ludii_config.json
```

Sửa toàn bộ siêu tham số trong JSON, `CONFIG` ở `run_pipeline.py`, hoặc `--set`. Runner gồm supervised policy/value nếu có nhãn → self-play/SAC giữa elite và frozen opponent → lưu elite → chọn parent → crossover/mutation → đánh giá thế hệ mới → test baseline đổi bên → báo cáo và hình. [Toàn bộ tham số và giao thức](../Experiments/README.md).

`pipeline.ipynb` chạy riêng Qubic, mặc định smoke 1 epoch/1 generation. Root `All_Games_Pipeline.ipynb` tự nhận Qubic là môn thứ 16: đặt `TRAIN_GAMES=['Qubic']`, `TEST_GAMES=['Qubic','Toono']` để chạy cùng môn và các nhánh zero-shot/fine-tune/scratch. Chọn Ludii trong notebook chung bằng:

```python
GAME_CONFIGS['Qubic'] = json.loads((root/'Qubic/pipeline_ludii_config.json').read_text())
# Nếu đang smoke, giảm các ngân sách trong dict này như cell smoke mẫu.
```

Mỗi lần chạy dùng output mới trong `AI-Work/outputs/boardgame-experiments` hoặc đường dẫn bạn chọn; notebook riêng dùng `AI-Work/outputs/qubic-experiments`. Báo cáo gồm config, provenance/hash dữ liệu, lịch sử supervised/SAC/fitness, checkpoint/elite, phả hệ variation, trận test, CI và PNG/SVG/HTML.

## Biểu diễn và API native theo Chess

- `rules.py`: trạng thái + variant + root/history, kiểm đếm quân/lượt, move và outcome.
- `topology.py`: 64 node `i=16*z+4*y+x`; 76/56 winning lines. 76 site của engine Ludii là 64 ô chơi + 12 ô ngăn cách; native không biến ô ngăn cách thành node/hành động.
- `encoding.py`: 14 feature/node, gồm empty/P1/P2/turn, tọa độ, độ liên thuộc đường thắng, ngữ cảnh quân, mức lấp đầy, last-site nếu có lịch sử, cờ variant. Không bịa last-site cho vị trí tĩnh từ corpus.
- `actions.py`: 64 placement ID, tên `a1@1`..`d4@4` (cột, hàng, tầng, đánh số từ1). Candidates chỉ gồm ô hợp lệ; `source=-1`, target là ô đặt quân, related là các node cùng đường thắng, 9 feature/action.
- `hypergraphs.py`: incidence64×76 hoặc64×56; mỗi cột gồm4 ô của một đường thắng.
- `session.py`, `policy.py`, `checkpoints.py`: dùng đúng `GeneralBoardAgent` của lõi; native checkpoint gắn game/representation/features và load giao dịch.
- `supervised.py`, `engine.py`, `self_play.py`, `replay_rl.py`, `population.py`, `metrics.py`, `report_pipeline.py`: supervised, bounded teacher, replay cùng người chơi, SAC đầy đủ, modular ESP lịch sử và fixed-opponent metrics. Native population lấy variant từ dataset; không trộn variant.
- `render.py`: SVG bốn tầng; `ludii_oracle.py`: đối chiếu độc lập với game chính thức.

```sh
python -m Data.train --game Qubic --epochs 10 --output /LOCAL_HOME/Downloads/AI-Work/outputs/qubic-supervised
python -m Qubic.supervised --train --dataset Data/Qubic/rows.jsonl --epochs 10
python -m Qubic.self_play --train --games 10 --variant standard76
python -m Qubic.population --checkpoint /absolute/native-actor.pt --dataset Data/Qubic/rows.jsonl
python -m Qubic.ludii_oracle --games 50 --all-lines --draw-fixture
```

`Data.train`/các module native dùng checkpoint native; `run_pipeline.py` dùng schema chung để transfer. Converter native→universal có sẵn. Loader universal cũng hỗ trợ mở rộng actor schema 15 môn ngay trước khi thêm Qubic: giữ cột cũ, đặt trọng số cột mới bằng0, kiểm fingerprint; không phục hồi optimizer/SAC hoặc ESP archive cũ bằng phép mở rộng này.

## Dữ liệu và kiểm chứng

[Data/Qubic](../Data/Qubic/README.md) giữ nguyên file nguồn, URL pinned commit, SHA256, ghi công và điều kiện sử dụng. Nhãn là nước chiến lược của P1 cho `standard76`, **policy-only**; không gọi là ván người, puzzle đầy đủ, hoặc nhãn cho Ludii56. Split theo canonical position dưới192 automorphism của standard line graph, không tách đối xứng qua train/validation/test. Các split vẫn cùng một dictionary; không phải các book/ván độc lập.

Loader trong Experiments từ chối corpus khác variant với board cấu hình. Cấu hình Ludii dùng teacher có sẵn để sinh dữ liệu vào output khi bạn chọn `generate_teacher`, ghi rõ nguồn; không ghi dữ liệu sinh vào `Data/`. [Kết quả kiểm tra](VALIDATION.md).
