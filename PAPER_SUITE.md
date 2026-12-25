# Chạy lại thí nghiệm Paper Architectures trên máy Windows khác

`run-paper-suite.ps1` chạy tám baseline theo đoạn PowerShell gốc. Seed mặc định là `1729`. Script giữ preset `paper`, thứ tự original/project và kiểm tra tách tập huấn luyện Ludii 150 cây. Các tệp cấu hình dùng đường dẫn được tạo từ chính bản clone.

## 1. Chuẩn bị công cụ

Cài Git, PowerShell 7, Python 3.12 x64 có lệnh `py`, Java 21 x64 và WSL 2. Bộ gói WSL đã khóa cho Linux x86-64-v3 có AVX2. Máy cần kết nối mạng để cài Python, tải các bản phát hành của tác giả và build KataGo. [Cài WSL](https://learn.microsoft.com/windows/wsl/install) · [Python cho Windows](https://www.python.org/downloads/windows/) · [Temurin Java](https://adoptium.net/temurin/releases/?version=21)

Nếu chưa có Ubuntu trong WSL, mở PowerShell với quyền quản trị và chạy:

```powershell
wsl --install -d Ubuntu-24.04
```

Khởi động lại nếu Windows yêu cầu. Mở Ubuntu một lần để tạo tài khoản Linux. Trong cửa sổ Ubuntu, cài công cụ hệ thống:

```bash
sudo apt-get update
sudo apt-get install -y git curl ca-certificates bzip2
```

Dùng `wsl --list --verbose` để xác nhận tên distro và phiên bản WSL. Có thể truyền tên distro đang dùng vào `-WslDistribution`. [Lệnh WSL](https://learn.microsoft.com/windows/wsl/basic-commands#list-installed-linux-distributions)

## 2. Clone và cài runtime

Mở PowerShell 7. Chọn thư mục trên một ổ Windows mà WSL gắn được rồi clone:

```powershell
git clone https://github.com/ToanLe05/HGNN_boardgame.git
Set-Location HGNN_boardgame
pwsh -NoProfile -ExecutionPolicy RemoteSigned -File .\setup-paper-suite.ps1 -WslDistribution Ubuntu-24.04
```

Nếu Java chưa có trong `JAVA_HOME` hoặc `PATH`, truyền `-JavaHome` với thư mục cài Java 21 đã có. Thư mục đó chứa `bin\java.exe` và `bin\server\jvm.dll`.

Script tạo `.venv` trong repo, cài các package Windows và nạp Ludii, ECJ, TinyCC cùng đối thủ PGX theo SHA-256. Nó tạo môi trường Graph-Tool/PyG trong cache Linux, build KataGo EIGEN tại revision đã pin và ghi cấu hình hai runtime vào `.venv/tools`. Lần cài đầu có thể cần tải nhiều gói và mất thời gian build C++.

Archive SQLite đi kèm là 5.400 ván round-robin của dự án dùng cho Ludii native. Các tải xuống còn lại được lưu cục bộ khi runner cần, gồm dữ liệu puzzle và checkpoint Searchless Chess, mã tác giả AlphaViT, GNN-Hex/Rainbow, Ludii và KLENT, cùng các trọng số Go.

## 3. Kiểm tra rồi chạy

Chờ bộ cài in `[READY]`. Có thể kiểm tra độc lập sau khi đổi thư mục hoặc thay runtime:

```powershell
pwsh -NoProfile -ExecutionPolicy RemoteSigned -File .\run-paper-suite.ps1 -Check
```

Preflight kiểm tra tệp đã pin, module Windows/WSL, KataGo và 16 lệnh `plan`. Sau đó chạy:

```powershell
pwsh -NoProfile -ExecutionPolicy RemoteSigned -File .\run-paper-suite.ps1
```

Ví dụ chọn một baseline với cùng preset:

```powershell
pwsh -NoProfile -ExecutionPolicy RemoteSigned -File .\run-paper-suite.ps1 -Models Searchless_Chess
```

Mỗi đợt có thư mục mới `outputs/paper_reproduction/paper-<id>/`. Xem bảng `OK`, `FAIL`, `BLOCKED`, `SKIP` khi đợt kết thúc. Mỗi giai đoạn đã mở có `run.json` và log riêng. KLENT project chỉ bắt đầu khi `final.keras` từ lượt fit original qua kiểm tra seed và SHA-256. Có thể chạy lại một baseline bằng `-Models` sau khi sửa nguyên nhân trong `run.json`.

## Phạm vi của lượt chạy

- Searchless Chess đánh giá puzzle với checkpoint 9M đã phát hành. GNN-Hex đánh giá GNN-S và chạy Rainbow train theo preset paper.
- Ludii original fit hai RF với 150 cây và kiểm tra `split.json` để loại game đánh giá khỏi tập fit. Ludii project dùng Qubic `ludii56` làm track giữ riêng.
- Polygames original cần checkout C++/JNI đã build và tám GPU CUDA trong cùng một runtime Linux. Bộ cài mặc định chuẩn bị CPU và launcher ghi `BLOCKED` cho nhánh original nếu thiếu GPU. Polygames project vẫn chạy trên Windows.
- GraphAra cần HexAra và tài nguyên MoHex. Full Go Adversary victim-play/fit cần pipeline phân tán của tác giả. Nhánh native của Dragonchess cần trọng tài ba tầng. Launcher ghi rõ những trường hợp này.

### Bật Polygames original trên máy có tám GPU

Dùng Python Linux có PyTorch CUDA và kiểm tra `torch.cuda.device_count()` trả về ít nhất 8. Chuẩn bị checkout Polygames `eb5390e57cc38e5287bf6dcfb420308a5995d194` với submodule và JAR Ludii 1.1.6 theo [hướng dẫn Polygames](Baseline_Model/Polygames_Transfer_Reproduction/README.md). Bản vá build đã dùng với Torch 2.8 nằm trong `repro/paper_suite/polygames-build.patch`. Sau khi build và kiểm tra import `torch`, `tube` và `polygames`, đặt `polygames_python`, `polygames_checkout`, `java` và `javac` trong `.venv/tools/paper-native.json` thành các đường dẫn bên trong distro WSL. `polygames_python` có thể là wrapper thiết lập `JAVA_HOME`, đường dẫn thư viện JNI và thư mục extension đã build trước khi gọi Python.

Kiểm tra lại bằng `-Check` trước khi chạy preset paper. Budget original đặt tám thiết bị và 20 giờ cho mỗi pha chạy chuẩn. [Mã và cài đặt Polygames](https://github.com/facebookarchive/Polygames#installation)

## Win score và nAUC của các paper runner

Mỗi lệnh `run` của `run_original.py` hoặc `run_project.py` lưu `win_score.csv` và
`win_score.json` cạnh `run.json`. Tệp CSV có một hàng cho mỗi series, checkpoint
và đối thủ. JSON ghi lịch mở ván, bàn, cấu hình đối thủ và các đường cong. Chi tiết
ván có trong `win_score_games/` nếu runtime trả kết quả từng ván. Kết quả có sẵn
của paper được lưu thành series riêng theo giao thức đã thực sự chạy.

Bật `--win-score` để đánh giá thêm trên panel cố định. Mặc định dùng Random, UCT
và một đối thủ trong roster của đúng game. Hex và GameOfY chọn Ludii MC-GRAVE.
Xiangqi chọn Pikafish 2026-09-06 khi runner có checkpoint Xiangqi tương thích.
Dùng `--score-opponent` nhiều lần để chọn tên cụ thể, và `--score-games` để đặt
số ván chẵn cho mỗi đối thủ tại một checkpoint. Panel dùng cùng mở ván ở hai
bên. Preset `paper` mặc định 100 ván/đối thủ, preset `smoke` dùng 2 ván/đối thủ.

Bộ cài chuẩn bị Ludii 1.3.14. Với engine ngoài như Stockfish, KataGo hoặc
Pikafish, đặt executable và trọng số theo [roster.json](Baseline_Model/FixedOpponents/roster.json)
và đối chiếu bản tải trong [assets.json](Baseline_Model/FixedOpponents/assets.json).
Nếu thiếu tài nguyên, lượt đánh giá đối thủ đó ghi lỗi trong `win_score_games/`.
Random và UCT dùng mã trong repo.

```powershell
.\.venv\Scripts\python.exe -B Baseline_Model/Paper_Architectures/GNN_Hex/run_project.py run --preset smoke --stage native-eval --game Hex --target-size 7 --win-score --score-games 2 --score-opponent Random --score-opponent UCT --score-opponent 'Ludii MC-GRAVE'
```

Lệnh sau bật panel cho các lượt chạy với ngân sách huấn luyện paper.

```powershell
pwsh -NoProfile -ExecutionPolicy RemoteSigned -File .\run-paper-suite.ps1 -WinScore
```

| Runner | Dữ liệu dùng được |
| --- | --- |
| AlphaViT original/project | Đếm nước bootstrap và self-play trước augmentation theo từng phase. Lưu kết quả MCTS của paper. Panel bổ sung hỗ trợ Othello 6×6 và 8×8. |
| GNN-Hex original/project | `train --win-score` lưu mốc action thực ở GNN-S/L và đo trên Hex native cùng cấu hình bàn. Các lượt đánh giá checkpoint phát hành có điểm đối đầu ở một thời điểm. |
| Polygames project / GRUSM-ESP project | Lưu mốc trước, trong và sau huấn luyện cho panel. Polygames ghi riêng số nước trong cây tìm kiếm. GRUSM đếm nước của các ván fitness và đo champion trên các mở ván đánh giá riêng. |
| Dragonchess-CMAES original | Đếm nước các ván fitness và đo checkpoint trên panel riêng với Random, Jackman và Gygax. Thống kê Swiss có series riêng. |
| KLENT original/project | Original ghi số nước self-play PGX và điểm với PGX Go 9x9 v0 theo vòng. Panel native có thể dùng các checkpoint đã lưu. Project đánh giá policy đã fit ở một thời điểm. |
| Searchless Chess / Go Adversary / Ludii Hyper-Agents | Chơi với đối thủ tương thích ở checkpoint có sẵn. Các nhánh fit offline hoặc chỉ đánh giá có điểm đối đầu riêng, còn trục huấn luyện online để trống. |
| Polygames original | Xuất điểm C++/JNI với checkpoint scratch của paper. Log tổng hợp hiện thiếu số nước huấn luyện thật tại checkpoint. |
| GRUSM-ESP Atari original / Dragonchess project | Atari dùng episodic return một người chơi. Project chưa có trọng tài Dragonchess ba tầng. |

`environment_steps` đếm nước đã thực hiện trong môi trường huấn luyện của phase,
gồm các lượt self-play thực. `evaluation_steps` và `evaluation_candidate_moves`
đếm nước đánh giá sau mở ván. Điểm bằng `(thắng + 0.5 × hòa) / số ván hoàn tất`.
Nếu một ván trong lịch bị cap, lỗi hoặc đi sai luật, điểm chính của lịch để
trống. `completed_score` vẫn cho biết điểm trên các ván đã hoàn tất. Khi runtime
tác giả chỉ trả tỷ lệ tổng hợp, series riêng giữ điểm theo giao thức tác giả và
ghi rõ phần trạng thái hoặc số nước từng ván còn thiếu.

Để vẽ đường cong, dùng `environment_steps` và `score`, nhóm theo `series` và
`opponent`. `nAUC_actions` được tính bằng hình thang trên khoảng action đã đo.
Khi so giữa mô hình hoặc seed, dùng cùng game, biến thể, đối thủ và giao thức,
rồi tích phân trên phần giao của các khoảng action. `normalized_auc` hỗ trợ
`start` và `stop` để nội suy ở hai đầu khoảng chung. Các điểm đơn, checkpoint
thiếu action và khoảng có lịch đấu chưa hoàn tất cho nAUC trống.
