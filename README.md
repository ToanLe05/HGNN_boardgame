# HGNN_boardgame — Agent dùng chung, mỗi game một thư mục

> Bản công khai để theo dõi tiến độ HGNN Boardgame. Mỗi lần đồng bộ có thay đổi
> sẽ tạo commit để bạn xem mã nguồn, cấu hình và báo cáo đã cập nhật.
> Dữ liệu huấn luyện, checkpoint và runtime engine được lưu riêng.
> Hãy cài các gói Python từ [requirements-recovery.txt](requirements-recovery.txt)
> trước khi chạy các ví dụ.

[Cài đặt và chạy lại chín baseline Paper Architectures](PAPER_SUITE.md)

Lõi `hgnn_boardgame/` chứa kiến trúc và thuật toán Agent độc lập với luật game. `Chess/` chứa toàn bộ adapter, dữ liệu, thử nghiệm và công cụ chỉ phục vụ cờ vua tiêu chuẩn.

```text
HGNN_boardgame/
├── hgnn_boardgame/           # Lõi Agent dùng chung
│   ├── models.py            # HGNN, residual, policy/value theo ứng viên
│   ├── session.py           # Tạo model/optimizer với kích thước do adapter cung cấp
│   ├── hypergraphs.py       # Tiện ích H hình học từ rows/cols
│   ├── training.py          # REINFORCE on-policy
│   ├── replay_rl.py         # FIFO replay và lõi discrete SAC qua adapter
│   ├── population.py        # Genome, ESP mô-đun, lai/đột biến, lịch đấu
│   ├── evolution.py         # Tiến hóa incidence tùy chọn
│   └── storage.py           # Ghi artifact PyTorch nguyên tử
├── Chess/                   # Một game: cờ vua tiêu chuẩn
│   ├── encoding.py, actions.py, hypergraphs.py, environment.py, rules.py
│   ├── config.py, session.py, policy.py, checkpoints.py
│   ├── replay_rl.py, population.py     # Adapter cho thuật toán dùng chung
│   ├── supervised.py, self_play.py, report_pipeline.py, rl_experiment.py
│   ├── simulation.py, ludii_*.py, control.py, claim_calibration.py
│   ├── tests/, *.ipynb, *.md
│   ├── baseline_small/, rl_*/, report_*/, audit_*/, *.json
│   └── tools/stockfish/
├── tests/                   # Kiểm thử lõi với dữ liệu đồ chơi, không dùng luật cờ vua
├── agent_config.json        # Cấu hình kiến trúc/ESP dùng chung
├── requirements.txt         # PyTorch, NumPy
├── tools/java/              # Runtime dùng chung nhiều game
├── LudiiPythonAI/Ludii.jar   # Engine nhiều game, không chỉ Chess
├── tmp/                     # Tài liệu HGNN, dependency/scratch đã có
└── .venv/                   # Môi trường Python Windows dùng chung
```

## Chạy và kiểm tra

Chạy CLI từ thư mục gốc dự án, với Python có dependency phù hợp:

```sh
python -m pip install -r requirements.txt        # Chỉ lõi Agent
python -m pip install -r Chess/requirements.txt  # Thêm cờ vua/Ludii
python -m unittest discover -s tests -v
python -m unittest discover -s Chess/tests -v
python -m Chess.supervised --train --epochs 50
python -m Chess.self_play --checkpoint Chess/baseline_small/supervised_best.pt --output Chess/self_play_new
python -m Chess.population --checkpoint Chess/baseline_small/supervised_best.pt --output Chess/population_new --config agent_config.json
```

Notebook nằm trong `Chess/`, có bootstrap cho cả thư mục gốc và `Chess/`. Các artifact lịch sử đã chuyển vị trí, không chạy lại huấn luyện hoặc đổi trọng số. Import cờ vua trước đây như `hgnn_boardgame.encoding` nay là `Chess.encoding`; API lõi như `hgnn_boardgame.models` giữ nguyên. [Hướng dẫn cờ vua](Chess/README.md) mô tả pipeline và kết quả lịch sử. Notebook gốc trong `Chess/archive/` và script/log trong `Chess/.test-tmp/` là bản lưu lịch sử với đường dẫn cũ.

`Chess.config.PROJECT_ROOT` trỏ thư mục dự án, `CHESS_ROOT` trỏ `Chess/`. Dataset, độ dài ván, checkpoint mặc định và Stockfish thuộc `Chess/`; cấu hình Agent, Java và Ludii dùng chung ở ngoài. Binary portable hiện có là bản Windows; không chạy trực tiếp trên macOS. `.venv` Windows đã có cũng không phải môi trường macOS.

## Thêm game mới

Tạo thư mục/package riêng, ví dụ `NewGame/`, chứa luật, môi trường, encoder, action candidates, hypergraph, dữ liệu và kiểm thử riêng. Không thêm import game vào `hgnn_boardgame/`.

- Mạng nhận `X[N,F]`, `H[N,E]` và candidates gồm `source[M]`, `target[M]`, `related[M,N]`, `features[M,A]`; trả logits `[M]` và value `[1]`.
- Gọi `hgnn_boardgame.session.create_session` với cấu hình, `node_features_dim`, `action_features_dim`, `num_nodes` và H ban đầu tùy chọn. Cấu hình cung cấp `hidden_dim`, `num_evolved_hyperedges`, `hgnn_depth`, `policy_hidden_dims`, `value_hidden_dims`, `dnn_activation`, `learning_rate`.
- SAC nhận adapter có `create_buffer`, `action_names`, `forward`, `distribution`, `accepts_transition`. Adapter quyết định cách lưu observation, tên hành động và mask; lõi không biết FEN/UCI hoặc claim.
- ESP nhận evaluator do game cung cấp với `config`, `protocol` và `evaluate(agents)` trả records/games. Score/record hiện dùng giao thức puzzle_accuracy và W/D/L; game mới phải định nghĩa phép đo tương ứng. Đây là giao diện kỹ thuật dùng lại, chưa chứng minh transfer hoặc tự suy ra luật.

Checkpoint vẫn phụ thuộc kích thước đặc trưng, số nút/topology và phiên bản biểu diễn. Chuyển thư mục không làm checkpoint cờ vua tương thích tự động với game mới.

## Xiangqi

Đã thêm adapter cờ tướng riêng trong [`Xiangqi/`](Xiangqi/README.md): luật qua pyffish, biểu diễn 90 giao điểm, supervised, self-play/replay SAC, ESP, checkpoint và notebook. Xem [nguồn luật](Xiangqi/SOURCES.md) để biết giao thức AXF của engine và khác biệt với trọng tài WXF. Không thay đổi pipeline Chess hoặc notebook tham khảo gốc.

## Go

Đã thêm pipeline cờ vây riêng trong [`Go/`](Go/README.md): luật Tromp–Taylor/PSK, biểu diễn nhóm quân và khí, SGF, supervised, self-play/replay SAC, ESP, checkpoint, báo cáo và notebook. Xem [nguồn luật](Go/SOURCES.md) và [xác minh](Go/VALIDATION.md). Notebook `Go.ipynb` gốc giữ nguyên; lõi và adapter Chess/Xiangqi không đổi.

## Agon

[`Agon/`](Agon/README.md) chứa pipeline Agon/Queen's Guard mà `Agon.ipynb` nạp: topology 91 ô, captured flags và trả quân, supervised/search teacher, self-play/replay SAC, ESP, checkpoint, báo cáo và notebook. Xem [nguồn luật](Agon/SOURCES.md) và [xác minh](Agon/VALIDATION.md). Giữ nguyên notebook gốc và các adapter khác.

## Checker — English Draughts

[`Checker/`](Checker/README.md) chứa pipeline cờ đam English 8×8: luật WCDF với giao thức hòa tự động được ghi rõ, action theo toàn bộ chuỗi nhảy, PDN, supervised/search teacher, self-play/replay SAC, ESP, checkpoint, báo cáo và notebook. Xem [nguồn luật](Checker/SOURCES.md) và [xác minh](Checker/VALIDATION.md). Notebook `Checker.ipynb` gốc và các adapter khác giữ nguyên.

## Shogi

[`Shogi/`](Shogi/README.md) chứa pipeline Shogi 9×9: luật qua pyffish với giao thức JSA2025, 81 nút bàn và 14 hand slots, USI/SFEN, phong/thả/khai báo, supervised/search teacher/USI teacher tùy chọn, self-play/replay SAC, ESP, checkpoint, báo cáo và notebook. Xem [nguồn luật](Shogi/SOURCES.md), [xác minh](Shogi/VALIDATION.md) và [notebook chạy mới](Shogi/pipeline.ipynb). `Shogi.ipynb` gốc có output JSON bị cắt và được giữ nguyên; pipeline không phụ thuộc vào việc nạp file đó.

## Watermelon Chess

[`WatermelonChess/`](WatermelonChess/README.md) chứa pipeline21 điểm: luật single-surround với lựa chọn victim, HGNN, supervised/search teacher, self-play/replay SAC, ESP, checkpoint, báo cáo và notebook. Bản Ludii1.3.14 kiểm tra không có Watermelon dựng sẵn; mô hình `.lud` trong package là bản do dự án tạo để kiểm chứng, không gắn nhãn chính thức Ludii. [Data/WatermelonChess](Data/WatermelonChess/README.md) ghi nhận chưa tìm được corpus puzzle/human phù hợp. Notebook gốc giữ nguyên.

## Mu Torere

[`MuTorere/`](MuTorere/README.md) có pipeline9 điểm theo Ludii Wheel / Adjacent Enemy to Centre: HGNN, supervised, exact retrograde teacher, self-play SAC, ESP, checkpoint/report và notebook. Oracle kiểm chứng topology và toàn bộ graph có thể tới bằng game Mu Torere dựng sẵn trong Ludii. [Data/MuTorere](Data/MuTorere/README.md) có hai sơ đồ chiến thuật đã tải/chép/kiểm tra thành5 hàng policy; nguồn9 puzzle AiAi còn bị lỗi tải, không có corpus người. Notebook gốc giữ nguyên.

## Hex

[`Hex/`](Hex/README.md) có pipeline Hex chuẩn/swap: luật, HGNN169 node có padding cho bàn2..13, supervised, bounded teacher, self-play/replay SAC, ESP, checkpoint/report và notebook. [Data/Hex](Data/Hex/README.md) giữ500 puzzle và10.985 ván Wolve do engine sinh; loader hiện nhận2 puzzle bàn chuẩn và lấy mẫu64 ván, không gắn nhãn ván người. Oracle đã đối chiếu cả swap với Hex dựng sẵn trong Ludii.

## The Game of Y

[`GameOfY/`](GameOfY/README.md) có pipeline Y tam giác theo Ludii và bàn cong Kadon/Boardspace93 điểm: HGNN190 node có padding, supervised, teacher, self-play/replay SAC, ESP, checkpoint/report và notebook. [Data/GameOfY](Data/GameOfY/README.md) chứa271 bản ghi công khai; loader nhận31 ván giữa tài khoản người, tạo408 hàng supervised. Chưa có corpus puzzle phù hợp; cửa sổ8 ply được chọn rõ ràng.

## Score Four

[`ScoreFour/`](ScoreFour/README.md) có pipeline4×4×4 có trọng lực:64 node,76 đường thắng, supervised, bounded teacher, self-play/replay SAC, ESP, checkpoint/report và notebook. [Data/ScoreFour](Data/ScoreFour/README.md) giữ opening book công khai1.221 thế, loader nhận876 policy-only analysis rows và kiểm D4 chéo split. Chưa có corpus ván người/puzzle tải được; không gán điểm book thành value. Oracle đối chiếu với Ludii cả thắng và hòa bàn đầy.

## Dữ liệu thật dùng chung

[`Data/`](Data/README.md) chứa khoảng19,71 MB corpus gốc cho Chess, Xiangqi, Go, Checker, Shogi và mẫu chiến thuật nhỏ MuTorere cùng corpus Hex, GameOfY và ScoreFour: puzzle, ván người và ván engine được ghi nhãn riêng, có URL/credit/quyền sử dụng/SHA256 theo file. Mỗi môn có `real_data.py` riêng để nạp và tạo segments khai cuộc/đoạn cuối dài tương đương lời giải puzzle, giữ toàn bộ lịch sử, chia theo ván và lọc trùng vị trí chéo split. `Data.train` dùng lại HGNN/supervised adapters để train cả ba nhóm. Agon có loader và ghi nhận chưa tìm được corpus phù hợp, không có dữ liệu giả thay thế. Xem [xác minh dữ liệu](Data/VALIDATION.md).

## Havannah

[Havannah pipeline](Havannah/README.md) hỗ trợ bridge/fork/ring và pie; dữ liệu HGF LG mirror,824 policy-only rows, không khẳng định toàn bộ là ván người.

## Mini Hexchess

[Pipeline MiniHexchess](MiniHexchess/README.md) dùng pyffish cấu hình37 ô, đầy đủ supervised/self-play SAC/ESP/checkpoint/notebook. Corpus Green Chess có184 rows từ22 record hợp lệ (14 ván đủ dài để cắt); không có puzzle reference, fallback8 ply rõ ràng.

## Cập nhật huấn luyện dùng chung 10/11/2026

Đã áp dụng bốn thay đổi cho lõi và toàn bộ 13 adapter: ngân sách/log actor SAC, mask padding, HGNN `mean`/`symmetric`, mutation sigma 0.01 cùng phép đo thay đổi hành vi trên validation. Xem [hướng dẫn và tương thích checkpoint](TRAINING_IMPROVEMENTS.md).

## Bộ metric đánh giá

Đã có validation CE/accuracy/value error, score W/D/L với đối thủ cố định và đổi bên, telemetry bước/thời gian/update, learning curve, zero-shot/fine-tune, AUC/ngưỡng và forgetting. Xem [giao thức và cách chạy](METRICS.md).

## Bizingo

[Pipeline Bizingo](Bizingo/README.md) có luật157 ô theo Ludii, HGNN, supervised/teacher, self-play SAC, ESP, checkpoint, metric và notebook. [Dữ liệu](Data/Bizingo/README.md) gồm2 random-engine trials663 KB;24 policy-only rows chia16 train/8 validation, chưa có test độc lập hoặc corpus người/puzzle tìm được. TurnLimit không gán hòa.

## Toono

[Pipeline Toono](Toono/README.md) dùng graph17 điểm và shortest-distance3 theo Ludii; có supervised/teacher, self-play SAC, ESP, checkpoint, metrics và notebook. [Dữ liệu](Data/Toono/README.md) gồm2 completed random-engine trials21,5 KB, tạo24 policy/value rows (16 train/8 validation), chưa có public test độc lập hoặc human/puzzle corpus tìm được.

## Runner và notebook điều phối toàn bộ môn cờ

Mỗi môn có `run_pipeline.py` và `pipeline_config.json` cho supervised → self-play/SAC → elite/crossover/mutation → baseline test → báo cáo/hình. Mở [All_Games_Pipeline.ipynb](All_Games_Pipeline.ipynb) để chọn train/test games, zero-shot/fine-tune/scratch và nhiều seed. Schema chung cho phép giữ nguyên trọng số khi test chéo; không coi các native checkpoints khác biểu diễn là tự tương thích. Xem [hướng dẫn và toàn bộ siêu tham số](Experiments/README.md). Artifact mặc định ở `outputs/boardgame-experiments/` trong thư mục dự án.


## Qubic — 3D Tic-Tac-Toe

[Pipeline Qubic](Qubic/README.md) đã có adapter riêng và tích hợp runner/notebook chung thành16 môn. Hỗ trợ standard76 (mặc định,64 ô đặt tự do/76 đường thắng) và ludii56 (đúng luật Ludii,56 đường). [Data/Qubic](Data/Qubic/README.md) giữ nguyên dictionary Patashnik/Thompson2.929 nhãn chiến lược, policy-only và split theo192 đối xứng; chưa có corpus ván người/puzzle solution tải và xác minh được. [Notebook riêng](Qubic/pipeline.ipynb) chạy supervised, self-play/SAC, elite/crossover/mutation, baseline test và báo cáo. `Qubic.ipynb` tham khảo giữ nguyên; Score Four là trò có trọng lực khác Qubic.

## Windows: dự án chính ở D:

Thư mục dự án chính là `D:\HGNN_boardgame`. Chạy từ thư mục gốc bằng Python 3.12 trong `.venv` để các adapter nạp đúng dữ liệu và cấu hình.

```powershell
Set-Location -LiteralPath 'D:\HGNN_boardgame'
& '.\.venv\Scripts\python.exe' -B recovery_20261121\check_project.py --workers 2 --timeout 600
& '.\.venv\Scripts\python.exe' -B -m Toono.run_pipeline --help
```

[requirements-unified.txt](requirements-unified.txt) ghi các gói Python Windows
cho pipeline và baseline. Chọn `.venv\Scripts\python.exe` tại bộ chọn kernel.
Các engine cần thư viện Linux được gọi qua Ubuntu WSL. [Quy trình paper smoke](Baseline_Model/Paper_Architectures/PAPER_PIPELINE_REPORT.md).

Output của runner chung nằm trong `outputs/boardgame-experiments/`. Các CLI
native và checkpoint mới dùng `outputs/<game>/...` trong dự án; `--output` và
`checkpoint_dir` caller truyền vào vẫn được tôn trọng. Artifact lịch sử trong
`Chess/` giữ nguyên vị trí. Bảng đối chiếu và kiểm thử phục hồi nằm trong
`recovery_20261121/` và `recovery_20261122/`.

## Chạy tái lập thí nghiệm trên Windows
1. Cài Git, PowerShell 7, Python 3.12 x64 có lệnh py, Java 21 x64 và WSL 2. Nếu chưa có Ubuntu trong WSL, chạy lệnh sau trong PowerShell với quyền quản trị. Hướng dẫn cài WSL
```powershell
wsl --install -d Ubuntu-24.04
```
Mở Ubuntu lần đầu để tạo tài khoản Linux, rồi chạy trong cửa sổ Ubuntu.
```bash
sudo apt-get update
sudo apt-get install -y git curl ca-certificates bzip2
```
2. Mở PowerShell 7, clone repo và chạy bộ cài.
```powershell
git clone https://github.com/ToanLe05/HGNN_boardgame.git
Set-Location HGNN_boardgame
pwsh -NoProfile -ExecutionPolicy RemoteSigned -File .\setup-paper-suite.ps1 -WslDistribution Ubuntu-24.04 -WinScore
```
Nếu đã clone trước đó thì chạy trong PowerShell 7.
```powershell
git pull --ff-only
pwsh -NoProfile -ExecutionPolicy RemoteSigned -File .\run-paper-suite.ps1 -WinScore
```
Nếu bộ cài chưa tìm thấy Java, thêm `-JavaHome` kèm đường dẫn thực tế tới thư mục cài Java 21.

3. Chờ [READY], rồi chạy thí nghiệm. Có thể dùng lệnh đầu để kiểm tra lại bất cứ lúc nào.
```powershell
pwsh -NoProfile -ExecutionPolicy RemoteSigned -File .\run-paper-suite.ps1 -Check
pwsh -NoProfile -ExecutionPolicy RemoteSigned -File .\run-paper-suite.ps1
```
Kết quả và log từng lượt nằm trong `outputs/paper_reproduction/paper-<id>/`.

Thêm `-WinScore` khi gọi `run-paper-suite.ps1` để xuất điểm đối đầu và nAUC ở các nhánh tương thích. Xem [cách đọc kết quả](PAPER_SUITE.md#6-win-score-v%C3%A0-nauc-c%E1%BB%A7a-c%C3%A1c-paper-runner).
