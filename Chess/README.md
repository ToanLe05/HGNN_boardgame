> Cập nhật 06/11/2026: **khóa yêu cầu hòa trên toàn bộ train/validation/test**. Hypergraph mặc định nay là 64 ô và một hyperedge di chuyển hợp lệ cho mỗi quân. Các phần mô tả cơ chế cầu hòa và điểm số RL cũ bên dưới là lịch sử, không phải hành vi hiện hành. Xem `AUDIT_20261106.md`.

# Chess — adapter cờ vua cho HGNN_boardgame

Tiến hóa trọng số theo sub-population và lưu top-k: xem [POPULATION_ESP.md](POPULATION_ESP.md). Cấu hình mặc định k=10, alpha=0,5, 100 ván/agent; đường này là biến thể ESP theo mô-đun, tách biệt với tiến hóa incidence cũ.

Mã cờ vua nằm trong `Chess/`; lõi Agent dùng chung nằm ở `../hgnn_boardgame/`. Chạy CLI từ thư mục gốc dự án. Mã từ `hgnn-test.ipynb` được tách theo chức năng. Notebook hiện giữ ví dụ, cấu hình và thao tác chạy; bản gốc (bao gồm output và ghi chú cũ) nằm tại `archive/hgnn-test.original.ipynb`.

| Module (`Chess/` hoặc lõi dùng chung) | Chức năng |
| --- | --- |
| `../hgnn_boardgame/models.py` | HGNNLayer, EvolvableHGNNLayer, GeneralBoardAgent |
| `hypergraphs.py` | Tạo ma trận liên thuộc cho bàn cờ |
| `encoding.py` | Mã hóa trạng thái cờ vua thành tensor (64, 28) |
| `actions.py` | Mã hóa/giải mã nước đi, bao gồm phong cấp |
| `config.py` | Đường dẫn engine và tham số huấn luyện |
| `session.py` | Khởi tạo model, optimizer, ma trận H, số ván đã học |
| `policy.py` | Chọn nước hợp lệ từ policy HGNN |
| `../hgnn_boardgame/training.py` | Cập nhật policy và value sau ván đấu |
| `checkpoints.py` | Lưu/nạp model, optimizer và số ván đã học |
| `ludii_runtime.py` | Nạp JAR, khởi động JVM, tạo game Ludii |
| `ludii_moves.py` | Ánh xạ nước đi và xử lý phong cấp Ludii |
| `simulation.py` | Chạy một ván Stockfish đấu HGNN |

## Cài đặt

Chạy trong thư mục dự án với Python 3.10 trở lên:

```powershell
py -m venv .venv
.\.venv\Scripts\python -m pip install -r Chess/requirements.txt
```

Để mở notebook, cài Jupyter trong cùng môi trường hoặc chọn kernel đã có các thư viện trên. Phần encoder, model và kiểm thử không cần Java, Ludii hay Stockfish.

Đường simulator cũ `simulation.play_one_game` cần Java, Ludii JAR chứa `Chess.lud` và Stockfish executable. Self-play trong `report_pipeline`/`self_play` chỉ dùng python-chess và PyTorch, không cần các engine này. Cấu hình mặc định tự tìm các bản portable đã tải trong `tools/java/`, `LudiiPythonAI/Ludii.jar` và `Chess/tools/stockfish/stockfish/stockfish-windows-x86-64-universal.exe`. Có thể truyền đường dẫn khác hoặc đặt biến môi trường `STOCKFISH_PATH`. Import module không khởi động JVM, engine hay tự tạo thư mục checkpoint.

## Dùng từ Python

```python
from Chess.config import TrainingConfig
from Chess.session import create_session
from Chess.ludii_runtime import create_ludii_runtime
from Chess.simulation import play_one_game
from Chess.checkpoints import save_checkpoint, load_checkpoint

config = TrainingConfig(
    stockfish_path=r"C:\tools\stockfish\stockfish.exe",
    ludii_jar="LudiiPythonAI/Ludii.jar",
)
session = create_session(config)
runtime = create_ludii_runtime(config.ludii_jar)
stats = play_one_game(session, runtime, train=False, stockfish_depth=5)
print(stats)

# train=True học sau ván hoàn tất và tự lưu checkpoint.
# save_checkpoint(session)
# load_checkpoint(session)
```

`session.completed_games` giữ số ván đã cập nhật trọng số thành công. Mỗi lần gọi `create_session()` tạo một model và optimizer mới; dùng lại cùng session để học nhiều ván. Một JVM được dùng chung trong tiến trình; khởi động lại kernel nếu cần đổi JAR sau khi JVM đã chạy.

## Biểu diễn và policy

Mỗi ô là một nút chứa loại quân, màu quân, tọa độ và trạng thái ván cờ. `agent.encode(x, H)` trả embedding từng ô/quân. Các kết nối residual giữ thông tin riêng của nút qua các lớp truyền tin.

Policy dùng chung một bộ chấm điểm cho từng ứng viên: embedding ô đi, ô đến, trung bình các ô liên quan và 13 đặc trưng hành động (bốn kiểu phong cấp, bắt quân, bắt tốt qua đường, nhập thành, chiếu, số lần lặp của thế tiếp theo, ngưỡng lặp 3/5 lần đồng hồ hòa và cờ yêu cầu hòa). Đầu ra có đúng số phần tử bằng số ứng viên; không có lớp 4.288 logits. Mã action 4.288 chỉ còn là ID tương thích để lưu/giải mã nước cờ. Value vẫn dùng trung bình toàn bàn. Với trò chơi khác, cung cấp đặc trưng nút, H và các tensor ứng viên tương ứng; adapter môi trường hiện chỉ hỗ trợ cờ vua tiêu chuẩn.

H cờ vua mặc định có 64 nút ô và đúng một siêu cạnh cho mỗi quân còn trên bàn: ô nguồn cùng tập ô đích di chuyển hợp lệ của quân đó. `piece_movement_edges(board)` xét từng màu ở trạng thái giả định màu đó đến lượt, xóa en passant trái lượt; quân không đi được giữ cạnh đơn. Bàn ban đầu có H kích thước `[64,32]`. Không thêm hàng/cột/đường chéo, vùng tấn công hay cạnh footprint vào H mặc định. Footprint nằm riêng trong `candidates["related"]`, gồm ô đi/đến, ô trung gian, tốt bị bắt en passant và xe nhập thành.

`auto_generate_H_from_tensor(rows, cols)` là tiện ích hình học độc lập: nhận hai số kích thước và tạo H theo hàng, cột, cửa sổ 3×3. Tên hàm được giữ để tương thích; hàm không nhận tensor, không học cách sinh graph và không được dùng làm H mặc định của cờ vua.

`session.H` là H của bàn khởi đầu được tạo khi khởi tạo session, không tự cập nhật theo ván. `select_hgnn_move`, `ChessEnvironment.observe`, supervised và replay encoder đều tạo H từ Board tương ứng. Replay SAC lưu FEN gốc và toàn bộ nước UCI, dựng lại X/H/ứng viên khi học, cache tensor trong RAM; chỉ đường REINFORCE cũ giữ trực tiếp các tensor này trong bộ nhớ ván.

Encoder 28 đặc trưng giữ số lần lặp, quyền yêu cầu hòa, hòa tự động và độ dài lịch sử; halfmove clock chuẩn hóa theo 150. Môi trường giữ move stack và bảng đếm thế. FEN đơn lẻ không khôi phục lịch sử đã mất; tensor là bản tóm tắt lịch sử, không phải biểu diễn Markov đầy đủ cho mọi tương lai.

`rules.DRAW_CLAIMS_ENABLED=False` khóa yêu cầu hòa chủ động ở train, validation và test: không thêm ứng viên `CLAIM_DRAW`, `encode_candidates` và môi trường từ chối claim; policy chặn claim từ dữ liệu cũ, `calibrate_claims` cũng bị khóa. Encoder vẫn ghi các đặc trưng luật hòa. Hòa tự động, gồm stalemate, thiếu quân, lặp năm lần và luật 75 nước, vẫn kết thúc ván bình thường. ID claim 4288 và gate confidence/value được giữ để tương thích, không phải hành động đang được bật. `temperature=0` chọn logit cao nhất; temperature dương lấy mẫu; value theo bên đến lượt.

### Phạm vi đầu vào và thông tin giám sát

`GeneralBoardAgent.forward(X, H, candidates)` nhận tensor số có cấu trúc, trả logits `[M]` cho M ứng viên và value `[1]`. Board, Move, FEN, lịch sử UCI, JSON và đối tượng Ludii được các adapter xử lý trước/sau mạng. Chưa có đường nhận ảnh bàn cờ, ngôn ngữ tự nhiên hoặc tự suy ra luật; adapter hiện hỗ trợ cờ vua tiêu chuẩn, không hỗ trợ Chess960. Demo bàn 3×3 chỉ minh họa giao diện tensor.

Trong supervised, nước đúng của puzzle là nhãn policy; điểm Stockfish được biến đổi thành nhãn value và giữ dưới tên `teacher_cp` để truy vết. Trong `rl_experiment.OpponentPool`, điểm engine tính riêng được dùng cho potential reward shaping. Self-play qua `FrozenAgentOpponent` có potential bằng 0 và dùng kết quả ván. Các điểm engine không đi trực tiếp vào X, H hoặc đặc trưng ứng viên. Thống kê kiểm soát ô từ `control.py` phục vụ báo cáo, không là đặc trưng mạng hoặc thành phần fitness. Fitness ESP là `alpha*puzzle_accuracy + (1-alpha)*wins/games`.

## Tiến hóa cấu trúc

Agent cờ vua dùng `EvolvableHGNNLayer` ngay ở lớp đầu. Incidence rời rạc `[64,num_evolved_hyperedges]` (cấu hình hiện tại `[64,8]`) là buffer, không nhận gradient. `use_evolved_topology=False` mặc định: khi truyền H, buffer không được ghép thêm. Chỉ khi bật cờ, lớp đầu mới ghép buffer với H; các lớp sau dùng H theo trạng thái. ESP mô-đun trong `population.py`/`report_pipeline.py` tiến hóa trọng số, giữ buffer/cờ từ template và không tự bật hay tiến hóa topology. Nếu gọi riêng layer với `H=None`, layer dùng incidence ngay cả khi cờ False; đây là nhánh demo độc lập, không phải đường cờ vua mặc định. Optimizer chỉ học trọng số mạng. `evolve_topology` thực hiện quần thể gồm cha và các con đột biến bit, đánh giá fitness và giữ cá thể tốt nhất qua các thế hệ. Cha luôn tham gia để có elitism. Không dùng `H_logits` hoặc gọi gradient descent là tiến hóa.

```python
from hgnn_boardgame.evolution import evolve_topology

# evaluate_agent(agent) do caller cung cấp: fitness càng lớn càng tốt.
# Dùng cùng tập vị trí/ván và seed cho mọi cá thể để so sánh công bằng.
# history = evolve_topology(session, evaluate_agent,
#                           generations=5, population_size=8, seed=42)
```

Tiến hóa là bước chủ động giữa các đợt học, không tự chạy sau mỗi ván. Hàm đánh giá nhận bản sao agent; chỉ topology thắng được áp dụng, giữ nguyên trọng số và optimizer. Nếu đánh giá thất bại, agent gốc không đổi. Chạy tiến hóa sau khi đã học xong dữ liệu on-policy đang chờ.

Checkpoint phiên bản 3 lưu topology, trọng số, optimizer và số ván đã học. Checkpoint kiến trúc cũ bị từ chối; cần huấn luyện lại. Notebook đã cập nhật ví dụ và xóa output của kiến trúc cũ.

## Kiểm thử

```powershell
.\.venv\Scripts\python -m unittest discover -s Chess/tests -v
```

Kiểm thử bao gồm thứ tự ứng viên, embedding riêng từng ô, phong cấp, nhập thành, bắt tốt qua đường, cạnh phụ thuộc quân chắn, lịch sử khác nhau với cùng FEN, hòa yêu cầu/tự động, cập nhật gradient, chọn lọc tiến hóa, checkpoint và simulator giả lập không học từ ván chưa hoàn tất.


## Supervised hiện tại và baseline lịch sử

Đường train hiện tại lọc bằng `puzzle_rows`: chỉ 245 vị trí puzzle, chia 175/36/34 train/validation/test; loại toàn bộ synthetic claim kể cả mẫu có nhãn đi quân. Mặc định ghi kết quả mới vào `baseline_puzzles`, không ghi đè baseline cũ. `prepare()` hiện không tạo synthetic claim khi khóa hòa. Các số liệu 455 vị trí và kết quả dưới đây thuộc artifact lịch sử trong `baseline_small`, không mô tả tập train hiện tại.

Đã tải đúng tệp mẫu 100 puzzle Lichess (1.011.497 byte), không tải kho lớn: [nguồn CC0](https://github.com/mcognetta/lichess-combined-puzzle-game-db). Bản tải được giữ cùng SHA-256 trong `baseline_small/manifest.json` để kiểm tra nguồn. `supervised.py` chặn phản hồi tải lớn hơn 2 MB; graph cache chỉ nằm trong RAM. Chỉ giữ một checkpoint tốt nhất.

Dataset có 245 vị trí giải bài chiến thuật và 210 vị trí yêu cầu hòa tổng hợp. Các thế tổng hợp đặt halfmove clock = 100 trên bố trí quân hợp lệ; đây không phải lịch sử hòa thật trong dữ liệu Lichess. Nhãn Stockfish (5.000 nodes/vị trí, Hash 16 MB, một luồng) đánh giá khả năng tiếp tục sau khi bỏ quyền claim để không che mất thế thua. Với điểm <= -150 cp chọn claim; >= +150 cp chọn nước engine; bỏ vùng không rõ ràng. Không đưa điểm engine vào đầu vào mạng. Nhãn value theo bên đến lượt, có sàn 0 khi được nhận hòa.

Chia 70/15/15 ván gốc, seed 1729, không để các vị trí cùng ván hoặc biến thể yêu cầu hòa của chúng ở hai tập khác nhau. Sau lọc có 317/70/68 vị trí train/validation/test. Chạy hai seed 17 và 29, 50 epoch/seed, hidden_dim 64, Adam 0.002, batch 16, cross-entropy + 0.5 MSE. Giữ topology cố định trong baseline này để đo riêng học có giám sát. Chọn epoch và seed theo cross-entropy validation; chỉ đánh giá test sau khi chọn. Một lượt khởi động thử đã dừng trước test khi kiểm tra phân bố phát hiện thiếu nhãn claim âm; không dùng kết quả test để sửa dữ liệu.

```powershell
# Chỉ cần khi muốn tái tạo nhãn; gọi Stockfish cục bộ, không tải thêm nếu đã có nguồn.
.\.venv\Scripts\python -m Chess.supervised --prepare
# Huấn luyện lại từ dữ liệu đã lưu, không cần engine hay mạng.
.\.venv\Scripts\python -m Chess.supervised --train --epochs 50
```

Nạp model đã học:

```python
from Chess.config import TrainingConfig
from Chess.session import create_session
from Chess.checkpoints import load_checkpoint

session = create_session(TrainingConfig(hidden_dim=64))
load_checkpoint(session, "Chess/baseline_small/supervised_best.pt")
# play_one_game(session, runtime, train=False, temperature=0)
```

Xem [báo cáo baseline](baseline_small/REPORT.md), `metrics.json` và `test_predictions.json` cho kết quả và dự đoán cụ thể. Đây là phép kiểm chứng pipeline học trên tập nhỏ, không phải chứng minh Elo hay khả năng khái quát trên mọi thế cờ. Kiểm thử luật hòa ba lần dùng lịch sử thực trong unit test; baseline yêu cầu hòa hiện chỉ dùng các thế tổng hợp theo luật 50 nước.


## RL hai màu, replay và tập đối thủ

Từ 06/11/2026, yêu cầu hòa chủ động bị khóa toàn cục cả train/eval/test bằng `rules.DRAW_CLAIMS_ENABLED=False`; mask cũng áp dụng cho actor loss và target SAC. Quy tắc chỉ khóa train của đợt 20/10 là lịch sử. `model.train()`/`model.eval()` không bật lại quyền hòa. Hòa tự động vẫn hoạt động.

CLI train bỏ qua replay cũ không có dấu `training_claims_allowed=false` để tránh học các kết thúc do yêu cầu hòa theo luật cũ. Checkpoint vẫn nạp được; replay mới được thu thập theo luật mới. Các checkpoint, replay và báo cáo lịch sử không bị ghi đè. Nhãn yêu cầu hòa chỉ còn trong artifact lịch sử; supervised hiện lọc bỏ toàn bộ mẫu synthetic claim.

Đường SAC với đối thủ hỗn hợp dưới đây là `Chess.rl_experiment` + `replay_rl.DiscreteSAC`, không gọi REINFORCE. Pipeline tổng hợp hiện tại là `report_pipeline.ReportExperiment`: puzzle → elite self-play không engine → kế thừa mô-đun → fitness → ESP; xem notebook báo cáo 06/11. Actor bắt đầu từ checkpoint supervised 64 chiều. Replay FIFO tối đa 4.096 transition lưu root FEN + toàn bộ nước đi để khôi phục lịch sử hòa; graph tensor chỉ cache trong RAM. Buffer chỉ nhận ván đã kết thúc hợp lệ, ghi gzip sau mỗi ván.

Discrete SAC dùng hai Q, hai target Q (Polyak 0.01), Huber critic loss và tổng kỳ vọng chính xác trên tập hành động hợp lệ. Target terminal chỉ bằng reward; target chưa kết thúc là `r + gamma * sum(pi * (min(target_Q1,target_Q2) - alpha*log(pi)))`. Transition kéo dài từ lượt agent đến lượt agent kế tiếp, gồm cả nước đáp của đối thủ: cùng góc nhìn màu agent, không đảo dấu sai ở bootstrap. Gamma=0.99, alpha=0.02. Actor có KL 0.2 với supervised cố định và regularization value để hạn chế quên kiến thức; critic warmup 32 update. Đây là SAC có regularization prior, không phải REINFORCE hay PPO áp dụng tùy ý lên dữ liệu cũ.

Reward kết thúc +1/0/-1 theo màu agent. Reward trung gian là potential shaping `gamma*Phi(next)-Phi(current)`, với `Phi=0.3*tanh(cp/400)` theo góc nhìn agent và Phi(terminal)=0; Stockfish 3.000 nodes dùng để tính potential. Mạng không nhận cp vào đầu vào. Policy thu thập có 5% khám phá đều trên các ứng viên được cho phép. SAC là off-policy nên không cần gán importance ratio cho loss Q này; behavior probability vẫn được lưu để kiểm tra.

Agent luân phiên Trắng/Đen ở mỗi ván. Mỗi lượt đối thủ chọn độc lập trong hỗn hợp cố định: 50% Stockfish 19 ở 0.25 giây/nước, 25% Stockfish 19 ở 0.10 giây/nước và 25% supervised cố định. Lấy mẫu ở mỗi lượt giữ transition kernel của replay cố định. Cả hai cấu hình Stockfish đều Skill Level 20, `UCI_LimitStrength=false`, best move/MultiPV 1, Hash 512 MB; số luồng được ghi trong protocol (đợt này 6). Bản universal hiện có tự chọn mã máy phù hợp CPU; không tải engine/tablebase khác. Đây là mức kỹ năng đầy đủ trong ngân sách thời gian được ghi rõ, không phải tuyên bố sức mạnh tối đa với thời gian vô hạn.

`training_config.json` lưu `longest_game_plies` và `max_plies` theo đơn vị nửa nước. Sau mỗi ván train, kỷ lục và max_plies chỉ tăng; `TrainingConfig` tự nạp file này. Huấn luyện chạy đến kết thúc hợp lệ, không cắt theo max_plies. Vì ván tương lai có thể dài hơn mọi kỷ lục cũ, chính việc bỏ cutoff mới tránh được cắt ván. Điều này không đảm bảo chống mất điện, engine lỗi hoặc người dùng chủ động dừng. Simulator cũ cũng luân phiên màu và bỏ cutoff khi train; chỉ giới hạn đánh giá nếu caller truyền `max_plies` tường minh. REINFORCE cũ kiểm tra `policy_version` và từ chối dữ liệu cũ/không có version.

Protocol được ghi trước huấn luyện tại `rl_small/protocol.json`: 6 khai cuộc train, 2 validation, 4 test riêng; cùng khai cuộc, màu và đối thủ cho supervised/RL. Sau mỗi 8 ván, chọn checkpoint bằng điểm validation, tie giữ checkpoint sớm hơn. Test gồm 16 ván/model (4 khai cuộc × 2 màu × 2 đối thủ: Stockfish mạnh nhất trong cấu hình thử và supervised), không update trọng số/gate từ test. Điểm = thắng 1, hòa 0.5, thua 0. Bootstrap ghép cặp theo nhóm khai cuộc; chỉ 4 nhóm nên khoảng tin cậy còn yếu. Engine đa luồng và thời gian thực có thể tạo sai khác dù cùng seed.

```powershell
# Chạy một thí nghiệm mới; script từ chối ghi đè protocol đã tồn tại.
.\.venv\Scripts\python -m Chess.rl_experiment --episodes 24
```

`rl_small/rl_best.pt` là actor chọn bằng validation; `resume_sac.pt` giữ actor, critics, targets, optimizers và RNG; `replay.json.gz` giữ dữ liệu cũ. CLI tiếp nối cần thư mục đầu ra mới, checkpoint SAC, replay và file JSON chứa các khai cuộc test mới. Lịch màu, seed thu thập và số update tiếp tục từ checkpoint. Protocol cũ được giữ nguyên. Chưa tự thay checkpoint supervised mặc định nếu chưa có bằng chứng cải thiện độc lập; xem `rl_small/REPORT.md` cho kết quả đợt đầu.

```powershell
.\.venv\Scripts\python -m Chess.rl_experiment --episodes 8 --resume Chess/rl_small/resume_sac.pt --warm-replay Chess/rl_small/replay.json.gz --output Chess/rl_continue --test-openings Chess/continuation_test_openings.json
```

Đây là đợt tiếp nối riêng với test đã chốt trước khi chạy, không phải chạy lại test cũ để chọn model. Khi tạo đợt tiếp theo, phải dùng khai cuộc chưa đánh giá ở mọi đợt trước; kiểm tra tự động hiện chặn tập train, validation và test ban đầu.

Tài liệu thuật toán: [Discrete SAC](https://arxiv.org/abs/1910.07207). Phiên bản engine: [Stockfish 19](https://github.com/official-stockfish/Stockfish/releases/tag/sf_19).


Đợt RL lịch sử được mô tả ở trên sử dụng `--warm-replay rl_warmup_shared_q/replay.json.gz`: 436 transition từ 22 ván hoàn tất của một lượt thu thập ban đầu. Lượt đó dừng trước test vì phát hiện hai Q khởi tạo trùng; dữ liệu môi trường vẫn hợp lệ cho SAC. Actor của lượt sửa khởi tạo lại từ supervised, hai Q có head độc lập; không nạp weights của lượt lỗi. Vì vậy tổng số ván thu thập cho thí nghiệm gồm 22 ván warm-up và 24 ván mới, không phải chỉ 24 ván. Folder warm-up giữ replay và log để kiểm tra nguồn, đã bỏ checkpoint lỗi để tiết kiệm dung lượng.


## Phân tách đa game

Dataset, notebook, báo cáo và cấu hình độ dài ván nằm tại `Chess/`. `agent_config.json` nằm ở gốc dự án; Java/Ludii dùng chung ở ngoài. Lõi HGNN/session/SAC/replay/ESP/topology/REINFORCE ở `hgnn_boardgame`; `Chess.replay_rl` và `Chess.population` chỉ cung cấp adapter, đánh giá và metadata cờ vua. Xem [cấu trúc và giao diện thêm game](../README.md). Các đường dẫn trong protocol/log/checkpoint lịch sử được giữ nguyên để truy vết; loader dùng vị trí hiện tại cho tài nguyên cờ vua.


## Dữ liệu Internet dùng cho supervised

Mẫu dữ liệu thật và hướng dẫn nằm ở [Data/Chess/README.md](../Data/Chess/README.md). Bộ nạp riêng là [real_data.py](real_data.py), dùng `build(...)` và `load_rows(...)`; dữ liệu được cắt theo độ dài puzzle, giữ lịch sử và chia theo ván. Dùng `python -m Data.train --game Chess --output PATH` để train cả puzzle, khai cuộc và đoạn cuối, hoặc xem Data/README.md để xuất rows.

## Cập nhật huấn luyện 10/11/2026

Lõi và adapter đã có ngân sách actor SAC sau warmup, node mask, tùy chọn chuẩn hóa HGNN và mutation sigma 0.01 kèm probe validation. Xem [cấu hình, log và tương thích checkpoint](../TRAINING_IMPROVEMENTS.md). Model mới mặc định `symmetric`/`masked`; checkpoint cũ giữ `mean`/`all`.

## Bộ metric đánh giá

Đã có validation CE/accuracy/value error, score W/D/L với đối thủ cố định và đổi bên, telemetry bước/thời gian/update, learning curve, zero-shot/fine-tune, AUC/ngưỡng và forgetting. Xem [giao thức và cách chạy](../METRICS.md).
