# Tái lập thí nghiệm baseline trên Windows từ đầu

Làm lần lượt **bước 1 đến bước 6** để cài từ máy Windows mới, chạy lô baseline với ngân sách `paper` và mở kết quả. Các khối lệnh có thể sao chép nguyên khối. Chỉ dùng các mục nâng cao khi cần chạy thêm bài hoặc biến thể cụ thể.

**Hai kiểu chạy.** `run_original.py` chạy bản điều phối theo mã, luật hoặc giao thức tác giả. `run_project.py` chạy bản tích hợp với luật và môi trường của HGNN_boardgame. Xem `differences_from_paper` trong `run.json` để biết cấu hình thực tế của từng lượt.

**Máy có thể chạy đến đâu?** Một máy Windows có CPU phù hợp có thể chạy các phần trong lô mặc định mà runtime hỗ trợ. [Bảng phạm vi](#7-phạm-vi-của-từng-baseline) chỉ ra các phần cần dữ liệu lớn, GPU, runtime lịch sử hoặc cầu nối luật chưa có. Ví dụ, Polygames original cần **8 GPU CUDA** và ChessBench train cần **2.148 shard action-value** hoặc một file Bagz đã gộp. GPU, dữ liệu và quyền truy cập cần chuẩn bị trước khi chạy các phần đó.

## 1. Cài công cụ trên Windows

Cần **Windows x64**, CPU Intel hoặc AMD hỗ trợ AVX2, Internet và quyền quản trị để bật WSL. Dùng Windows 11 hoặc Windows 10 đủ điều kiện cài WSL 2. Chọn ổ có đủ chỗ cho dữ liệu và checkpoint. [Yêu cầu của Microsoft về WSL](https://learn.microsoft.com/windows/wsl/install)

1. Bấm **Start** rồi tìm **Windows PowerShell**. Chọn **Run as administrator** nếu Windows hỏi quyền cài đặt.
2. Trong cửa sổ đó, dán lệnh sau và bấm **Enter**.

```powershell
winget --version
```

Nếu lệnh chưa có, mở **Microsoft Store**, tìm **App Installer**, chọn **Install** hoặc **Update** rồi mở lại Windows PowerShell. [Cài WinGet](https://learn.microsoft.com/windows/package-manager/winget/)

3. Dán bốn dòng sau. Chờ mỗi chương trình cài xong và chọn **Yes** nếu Windows hỏi quyền.

```powershell
winget install --id Git.Git --exact --source winget --architecture x64 --accept-source-agreements --accept-package-agreements
winget install --id Microsoft.PowerShell --exact --source winget --architecture x64 --accept-source-agreements --accept-package-agreements
winget install --id Python.Python.3.12 --exact --source winget --architecture x64 --accept-source-agreements --accept-package-agreements
winget install --id EclipseAdoptium.Temurin.21.JDK --exact --source winget --architecture x64 --accept-source-agreements --accept-package-agreements
```

Nếu máy công ty chặn WinGet, cài theo các trang chính thức. Với trình cài Python, chọn Python **3.12 x64** và tùy chọn **Python Launcher** để có lệnh `py`. [Git cho Windows](https://git-scm.com/download/win) · [PowerShell 7](https://learn.microsoft.com/powershell/scripting/install/installing-powershell-on-windows) · [Python 3.12 x64](https://www.python.org/downloads/windows/) · [Temurin JDK 21](https://adoptium.net/temurin/releases/?version=21)

## 2. Cài Ubuntu trong WSL 2

1. Trong **Windows PowerShell mở với quyền quản trị**, chạy lệnh dưới đây. Nếu Windows yêu cầu khởi động lại, lưu công việc và khởi động lại trước khi tiếp tục.

```powershell
wsl --install -d Ubuntu-24.04
```

Nếu tải Ubuntu đứng ở 0%, mở lại PowerShell với quyền quản trị và chạy `wsl --install --web-download -d Ubuntu-24.04`. [Cài Ubuntu bằng WSL](https://learn.microsoft.com/windows/wsl/install)

2. Bấm **Start → Ubuntu 24.04**. Lần đầu, Ubuntu yêu cầu tạo tên tài khoản và mật khẩu. Con trỏ đứng yên khi gõ mật khẩu là bình thường.
3. Trong **cửa sổ Ubuntu**, dán các dòng sau. Nếu `sudo` hỏi mật khẩu, dùng mật khẩu Ubuntu vừa đặt.

```bash
sudo apt-get update
sudo apt-get install -y git curl ca-certificates bzip2
```

4. Mở **PowerShell 7** từ Start. Từ đây các khối có nhãn `powershell` chạy ở cửa sổ này. Các khối có nhãn `bash` chạy trong Ubuntu.

```powershell
git --version
pwsh --version
py -3.12 -c "import sys, struct; print(sys.version); print(8 * struct.calcsize('P'), 'bit')"
java -version
wsl --list --verbose
```

Tìm Python **3.12**, **64 bit**, Java **21** và dòng Ubuntu có cột `VERSION` bằng `2`. Nếu Ubuntu 24.04 đang ở phiên bản 1, chạy `wsl --set-version Ubuntu-24.04 2`. [Lệnh quản lý WSL](https://learn.microsoft.com/windows/wsl/basic-commands)

## 3. Tải dự án và chuẩn bị đối thủ

**Máy tải repo lần đầu.** Trong PowerShell 7, dán cả khối sau. Repo sẽ nằm trong thư mục `HGNN-lab\HGNN_boardgame` dưới thư mục tài khoản Windows.

```powershell
$Lab = Join-Path $env:USERPROFILE 'HGNN-lab'
New-Item -ItemType Directory -Force -Path $Lab | Out-Null
Set-Location -LiteralPath $Lab
git clone https://github.com/ToanLe05/HGNN_boardgame.git
Set-Location HGNN_boardgame
git rev-parse --short HEAD
```

**Máy đã tải repo.** Mở thư mục repo trong PowerShell 7 rồi chạy `git pull --ff-only`. Khi mở lại cửa sổ sau này, có thể quay về thư mục trên bằng `Set-Location (Join-Path $env:USERPROFILE 'HGNN-lab\HGNN_boardgame')`.

### 3.1 Cài runtime của dự án

Chạy trong thư mục vừa clone. Nếu `wsl --list --verbose` hiện một tên Ubuntu khác tên trong ví dụ, đổi đúng giá trị sau `-WslDistribution`.

```powershell
pwsh -NoProfile -ExecutionPolicy RemoteSigned -File .\setup-paper-suite.ps1 -WslDistribution Ubuntu-24.04
```

Lệnh này tạo `.venv` trên Windows, tải các tài nguyên đã khóa checksum và dựng môi trường Graph-Tool, PyG, cầu nối Java cho Ludii và KataGo CPU trong WSL. Phần biên dịch C++ có thể chạy khá lâu. Giữ cửa sổ mở đến khi thấy `[READY]`.

Nếu báo chưa tìm thấy Java, dán khối sau để tìm thư mục Temurin do WinGet cài rồi chạy lại.

```powershell
$Java = Get-ChildItem -Path "$env:ProgramFiles\Eclipse Adoptium" -Directory -Filter 'jdk-21*' -ErrorAction SilentlyContinue |
    Where-Object { Test-Path (Join-Path $_.FullName 'bin\server\jvm.dll') } |
    Sort-Object Name -Descending | Select-Object -First 1
if (-not $Java) { throw 'Chưa tìm thấy Temurin JDK 21. Cài lại JDK 21 ở bước 1.' }
pwsh -NoProfile -ExecutionPolicy RemoteSigned -File .\setup-paper-suite.ps1 -WslDistribution Ubuntu-24.04 -JavaHome $Java.FullName
```

### 3.2 Cài engine đối thủ Chess và Go

`Random` và `UCT` đi kèm mã dự án. Bước 3.1 đã tải Ludii cho Hex và GameOfY. Chạy thêm dòng dưới đây để cài **Stockfish 19** và **KataGo 1.18.1 g170e-b15**, là hai đối thủ Chess và Go mặc định của panel.

```powershell
.\.venv\Scripts\python.exe -B -X utf8 .\repro\paper_suite\setup_assets.py fixed
```

Chờ dòng `[READY] Stockfish 19 and KataGo 1.18.1 g170e-b15`. Lệnh đối chiếu bản tải với [danh sách checksum](Baseline_Model/FixedOpponents/assets.json). [Roster](Baseline_Model/FixedOpponents/roster.json) ghi cấu hình từng đối thủ. Pikafish có trong roster Xiangqi, nhưng các paper runner trong bảng hiện chưa có mô hình Xiangqi tương thích để tạo điểm đối đầu ở game đó.

## 4. Chạy lô paper với WinScore

**Kiểm tra trước khi chạy.** Khối này kiểm tra môi trường và cách gọi runner.

```powershell
pwsh -NoProfile -ExecutionPolicy RemoteSigned -File .\run-paper-suite.ps1 -Check -WinScore
```

`[READY]` xác nhận các kiểm tra đã qua. Nếu bản cài WSL cũ báo `WSL Ludii bridge missing`, chạy lại bước 3.1. Dòng `[BLOCKED] Polygames/original` chỉ ra cấu hình hiện thiếu bản build CUDA hoặc 8 GPU. Bạn vẫn có thể chạy các nhánh còn lại. Muốn chạy thêm Polygames original, thực hiện [mục 8.4](#84-polygames-original-với-8-gpu) trước.

**Chạy lô mặc định.** Lệnh này chọn `paper`, seed `1729` và bật chấm điểm. Giữ cửa sổ PowerShell mở và để máy chạy cho tới khi có bảng trạng thái. Các lượt có thể mất nhiều giờ hoặc nhiều ngày tùy baseline và cấu hình máy.

```powershell
pwsh -NoProfile -ExecutionPolicy RemoteSigned -File .\run-paper-suite.ps1 -WinScore
```

Một số phần của bài báo cần chạy riêng theo mục 8. Nếu chỉ muốn chạy lại một mô hình đã sửa lỗi, chọn tên thư mục của nó. Ví dụ sau vẫn dùng ngân sách `paper`.

```powershell
pwsh -NoProfile -ExecutionPolicy RemoteSigned -File .\run-paper-suite.ps1 -WinScore -Models GNN_Hex
```

`-WinScore` dùng lịch đánh giá mặc định của preset `paper`. Panel chuẩn dùng **100 ván cho mỗi đối thủ, mỗi checkpoint**, đổi bên trên cùng khai cuộc. Những phép đánh giá có sẵn của từng bài báo dùng ngân sách riêng. Ludii original giữ đối thủ UCT của tác giả. Polygames original chấm với checkpoint scratch. Khi chuẩn bị một đợt đo để so sánh, giữ cùng biến thể bàn, seed và cấu hình đối thủ.

## 5. Mở kết quả

Khi lệnh chạy xong, đọc hai dòng `Output:` và `Results:` ở cuối cửa sổ.

| Mở ở đâu | Có gì trong đó |
| --- | --- |
| `outputs/paper_reproduction/paper-.../` | Checkpoint, log, dữ liệu từng giai đoạn và `run.json` của từng runner. Đây là số liệu gốc để đối chiếu bài báo. |
| `results/paper_reproduction/paper-.../suite_status.csv` | Mỗi bước launcher có một hàng, gồm cả bước báo `BLOCKED` hoặc `SKIP`. |
| `results/paper_reproduction/paper-.../runs.csv` | Chỉ mục các runner đã tạo `run.json`, kèm trạng thái và vị trí. |
| `results/paper_reproduction/paper-.../paper_metrics.json` | Các trường mà runner xuất trong `run.json`, gồm số liệu từng stage, cấu hình và khác biệt so với bài. File metric riêng vẫn nằm trong `outputs`. |
| `results/paper_reproduction/paper-.../win_score.csv` | Một hàng cho mỗi lần chấm một checkpoint với một đối thủ. |
| `results/paper_reproduction/paper-.../nauc_actions.csv` và `plots/` | nAUC và hình PNG cho những đường có đủ mốc nước huấn luyện và điểm hợp lệ. |

Để mở thư mục tổng hợp gần nhất từ PowerShell 7, dán cả khối này.

```powershell
$Report = Get-ChildItem -LiteralPath .\results\paper_reproduction -Directory |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
if ($Report) { Invoke-Item -LiteralPath $Report.FullName }
```

Mở `suite_status.csv` trước. `OK` là bước đã hoàn tất. `FAIL` có lỗi thực thi. `BLOCKED` đang thiếu điều kiện chạy. `SKIP` là nhánh được bỏ qua, có nguyên nhân ở cột `Detail`. Nếu cần xem một lỗi hoặc đối thủ cụ thể, mở `run.json`, `error.log`, `win_score.json` hoặc thư mục `win_score_games` ngay cạnh lượt chạy đó.

Các lệnh chạy riêng ở mục 8 ghi vào `outputs`. Sau khi chạy xong các phần riêng, hoặc sau khi một lô bị gián đoạn, chạy dòng dưới đây để gom những lượt `paper` đang có. Bộ gom tạo thư mục `results/paper_reproduction/summary-...` mới.

```powershell
.\.venv\Scripts\python.exe -B -X utf8 .\repro\paper_suite\export_results.py
```

## 6. Win score và nAUC của các paper runner

- **Trục ngang** là `environment_steps`, tức nước tương tác thật trong môi trường huấn luyện của từng phase. Số bước tối ưu, số mẫu offline, nước của cây tìm kiếm và nước đánh giá được ghi riêng khi có.
- **Trục dọc** là `score` của một đối thủ tại checkpoint. Thắng tính 1, hòa 0,5 và thua 0. Cột `evaluation_candidate_moves` là số nước do chính baseline chọn trong ván đánh giá sau khai cuộc. `evaluation_steps` đếm nước của cả hai bên sau khai cuộc.
- **Giá trị trống** cho biết thiếu số nước đã đo hoặc lịch đánh giá chưa hoàn tất. Xem `completed_score` để biết điểm trên các ván đã hoàn tất, rồi xem `truncated`, `errors` và `illegal_moves` để xác định phần còn thiếu. Series tổng hợp của tác giả có thể chỉ công bố điểm và số ván.
- **nAUC** là diện tích hình thang chia cho chiều dài khoảng nước đã đo. Một điểm win score ở checkpoint phát hành vẫn có ích để đối chiếu, nhưng chưa tạo thành đường nAUC. Khi so giữa mô hình hoặc seed, dùng cùng game, luật, bàn, đối thủ và giao thức đánh giá rồi lấy phần giao của các khoảng nước. Các PNG tự xuất hiển thị từng series riêng.

Muốn tự chọn đối thủ cho một runner, thêm `--win-score` và lặp `--score-opponent`. Tên có dấu cách đặt trong dấu nháy, ví dụ `--score-opponent 'Ludii MC-GRAVE'`. Bảng đối thủ thật và seed mở ván nằm trong `win_score.json` cạnh `win_score.csv`.

## 7. Phạm vi của từng baseline

| Baseline | `run_original.py` | `run_project.py` | Số liệu chính cần mở |
| --- | --- | --- | --- |
| Searchless Chess | Lô mặc định đánh giá đủ bộ puzzle với checkpoint phát hành 9M. Huấn luyện ChessBench và tournament có bước riêng ở mục 8.3. | Cùng checkpoint 9M, dùng luật Chess của dự án khi kiểm tra puzzle. Có thể chấm thêm các checkpoint tương thích. | `puzzles.json`. Nếu chạy train hoặc tournament, xem `holdout.json` và `tournament.pgn`. Fit offline không có nAUC theo số nước huấn luyện. |
| AlphaViT | Lô chạy transfer Othello 6×6 → 8×8, 3.000 vòng theo preset. Các cấu hình gốc còn có `single`, `multi` và `deep`. | Transfer 6×6 → 8×8 với luật Othello dự án. | `schedule_*_learning.json`, các stage paired MCTS trong `run.json`, đường WinScore theo nước bootstrap và self-play. |
| GNN-Hex | Lô chạy đánh giá checkpoint và Rainbow train GNN-S với ngân sách 200 triệu frame. GraphAra có runtime riêng ở mục 8.5. | Đánh giá checkpoint GNN-S trên Hex 9×9 và train Rainbow với cầu nối luật Hex native. | `author_checkpoint_evaluation.json`, `native_checkpoint_games.json`, `author_graphdqn_train.log` và đường WinScore theo frame đã chạy. |
| Go Adversary | Lô chạy matchup công bố cyclic với CP505, 600 lượt tìm kiếm của đối thủ tấn công và 1.000 ván. Huấn luyện phân tán cần pipeline tác giả. | Match và self-play 19×19 từ checkpoint phát hành, với luật native. | `author-games.json`, SGF, `project-games.jsonl` và điểm panel. Các lượt này đo checkpoint đã có. |
| Ludii Hyper-Agents | Lô fit hai RF 150 cây với kiểm tra tách game đánh giá, rồi chấm Java theo roster tác giả. | Lô fit và chấm held-out `Qubic:ludii56`. Mục 8.2 chạy GameOfY. | `split.json`, `evaluation/games.csv`, `groups.csv`, `evaluation/report.json`. Fit RF dùng dữ liệu offline. |
| KLENT | Lô dùng trainer PGX Go 9×9 với budget phát hành. | Dùng `final.keras` từ lượt original của cùng seed để chơi Go native. Launcher chạy bước này sau khi đối chiếu hash checkpoint. | `author_klent.log`, `final.keras`, `selfplay.json` và điểm PGX theo số nước. Lượt project dùng checkpoint đã fit. |
| Dragonchess CMA-ES | Lô chạy fit và Swiss 50 vòng. Các thông số CMA-ES mà paper không ghi đủ được chốt trong `fit/protocol.json`. | Cần trọng tài Dragonchess ba tầng. Nhánh này hiện ghi `unsupported`. | `fit/training.json`, `swiss/swiss.json` và đánh giá checkpoint trên Random, Jackman, Gygax. |
| Polygames | Hex 7×7 → 9×9. Cần runtime C++/JNI đã build, Ludii 1.1.6 và 8 GPU CUDA. Mỗi pha chuẩn dùng 20 giờ, rồi đánh giá 300 ván với 800 rollout. | Hex 7×7 → 9×9 với chuyển kênh Ludii và ngân sách tìm kiếm/huấn luyện của project. | `experiment/experiment.json` và log C++ ở original, `zero_vs_scratch.json`, `fine_vs_scratch.json` và đường WinScore ở project. Log C++ hiện thiếu trục nước huấn luyện tại checkpoint. |
| GRUSM-ESP | Atari, Python 2, ALE/FIFO và Condor của tác giả. Cần ROM, mẫu nhận diện và cấu hình có quyền dùng. Điểm Atari là episodic return. | Othello 6×6 → 8×8 theo cấu hình tiến hóa của project. Chạy riêng ở mục 8.1. | `source.json`, `scratch.json`, `transfer.json`, `random_source.json` và đường WinScore của bản Othello. |

`[READY]` là kiểm tra bộ cài. Tình trạng của mỗi thí nghiệm nằm trong `run.json`. Xem thêm `differences_from_paper` khi báo cáo kết quả bằng protocol, ngân sách hoặc luật của project.

## 8. Các phần chạy riêng và điều kiện bổ sung

Mở **PowerShell 7** ở thư mục repo. Dán khối này một lần mỗi khi mở cửa sổ mới để đặt các đường dẫn dùng bên dưới.

```powershell
$Py = Join-Path (Get-Location).Path '.venv\Scripts\python.exe'
$Paper = 'Baseline_Model/Paper_Architectures'
$Seed = 1729
$NativeFile = '.venv\tools\paper-native.json'
$Native = Get-Content -LiteralPath $NativeFile -Raw | ConvertFrom-Json
$LinuxRoot = (& wsl.exe -d $Native.wsl_distribution --exec wslpath -a (Get-Location).Path).Trim()
```

### 8.1 GRUSM-ESP project trên Othello

```powershell
& $Py -B "$Paper/GRUSM_ESP/run_project.py" run --preset paper --stage all --game Othello --source-size 6 --target-size 8 --seed $Seed --win-score
```

Để chạy original Atari, trước hết cần checkout có ALE/FIFO, mẫu nhận diện, Condor và ROM có quyền sử dụng. `.ini` của lượt paper dùng 200 thế hệ, quần thể 100, 5 lượt mỗi ứng viên và sticky action 0,25. Khi môi trường đó đã hoạt động trong Linux, chạy khối dưới đây và dán **đường dẫn Linux** tại mỗi câu hỏi. [Mã nguồn GRUSM-ESP](https://github.com/Greuseome/reuse/tree/785b15b4a484e1e3ad64f433657ee43b5f1f2e54)

```powershell
$AtariCheckout = Read-Host 'Dan duong dan Linux toi checkout Atari da chuan bi'
$AtariPython2 = Read-Host 'Dan duong dan Linux toi python2 cua Atari'
$AtariConfig = Read-Host 'Dan duong dan Linux toi file .ini Atari cua Pong'
wsl.exe -d $Native.wsl_distribution --exec $Native.python -B "$LinuxRoot/$Paper/GRUSM_ESP/run_original.py" run --preset paper --stage all --game Pong --seed $Seed --checkout $AtariCheckout --python $AtariPython2 --config $AtariConfig
```

Lặp cho game có trong cấu hình Atari của tác giả bằng cách chọn đúng file `.ini` và tên `--game`. Một bản clone Windows mới chỉ có sẵn đường chạy Othello ở trên.

### 8.2 GameOfY và Ludii MC-GRAVE

Dùng bản Hyper-Agents project trên track **GameOfY** có trong archive ghép cặp. Lệnh này fit riêng cho track giữ lại rồi chấm Random, UCT và Ludii MC-GRAVE.

```powershell
& $Py -B "$Paper/Ludii_Hyper_Agents/run_project.py" run --preset paper --stage all --game GameOfY --seed $Seed --win-score --score-opponent Random --score-opponent UCT --score-opponent 'Ludii MC-GRAVE'
```

Bàn GameOfY của archive được ghi trong kết quả. Để so với một thí nghiệm Y cỡ bàn khác, kiểm tra lại cấu hình bàn và luật trước khi ghép kết quả. Với Hex, lô mặc định đã chấm Ludii MC-GRAVE cho GNN-Hex và Polygames project. Lệnh dưới đây chạy track Hex của Hyper-Agents nếu bạn cần thêm kết quả RF trên bàn Hex trong archive.

```powershell
& $Py -B "$Paper/Ludii_Hyper_Agents/run_project.py" run --preset paper --stage all --game Hex --seed $Seed --win-score
```

### 8.3 Searchless Chess train và tournament

Phần này dành cho máy có dung lượng và tài nguyên cho ChessBench. Lô mặc định ở bước 4 chỉ đánh giá checkpoint 9M đã phát hành trên bộ puzzle. Để đánh giá checkpoint phát hành 136M hoặc 270M, đổi `--case` trong ví dụ.

```powershell
foreach ($Mode in 'original', 'project') {
    & $Py -B "$Paper/Searchless_Chess/run_$Mode.py" run --preset paper --stage puzzles --game Chess --case 270M --seed $Seed --win-score
    if ($LASTEXITCODE -ne 0) { break }
}
```

**Tải ChessBench action-value.** Chỉ chạy khối này nếu ổ đĩa còn chỗ cho khoảng 1,1 TB dữ liệu và phần checkpoint sinh ra. Mở Ubuntu, rồi khi được hỏi, dán đường dẫn Windows đến thư mục nằm trên ổ đủ chỗ. Ví dụ `D:\ChessBench` nếu máy có ổ D. Lệnh tải theo từng shard và lưu file hoàn tất. [Dữ liệu ChessBench của tác giả](https://github.com/google-deepmind/searchless_chess#downloading-the-datasets)

```bash
read -r -p 'Dan duong dan Windows toi thu muc ChessBench: ' CHESSBENCH_WINDOWS
CHESSBENCH=$(wslpath -a "$CHESSBENCH_WINDOWS")
mkdir -p "$CHESSBENCH/train" "$CHESSBENCH/test"
df -h "$CHESSBENCH"
```

Sau khi thấy ổ còn đủ chỗ, dán khối tiếp theo trong **cùng cửa sổ Ubuntu**.

```bash
(
set -e
root=https://storage.googleapis.com/searchless_chess/data
for ((i=0; i<2148; i++)); do
    printf -v shard 'action_value-%05d-of-02148_data.bag' "$i"
    target="$CHESSBENCH/train/$shard"
    if [[ ! -s "$target" ]]; then
        curl -fL --retry 4 "$root/train/$shard" -o "$target.part"
        mv -- "$target.part" "$target"
    fi
done
target="$CHESSBENCH/test/action_value_data.bag"
if [[ ! -s "$target" ]]; then
    curl -fL --retry 4 "$root/test/action_value_data.bag" -o "$target.part"
    mv -- "$target.part" "$target"
fi
find "$CHESSBENCH/train" -maxdepth 1 -name 'action_value-*-of-02148_data.bag' | wc -l
)
```

**Train.** Cài môi trường Searchless Linux theo [hướng dẫn tác giả](https://github.com/google-deepmind/searchless_chess#installation), có JAX tương thích với thiết bị, Grain và Apache Beam. Dùng cùng phiên bản phụ thuộc cho mọi lượt trong một so sánh. Chép đường dẫn tới Python của môi trường này và thư mục chứa `train`, `test` vào khối PowerShell dưới đây. `paper` gọi 10 triệu update, batch 4.096 theo runner. Khối lệnh dùng JAX CUDA và kiểm tra có thiết bị trước khi train.

```powershell
$ChessPython = Read-Host 'Dan duong dan Linux toi Python Searchless co JAX CUDA'
$ChessWindows = Read-Host 'Dan duong dan Windows toi thu muc ChessBench chua train va test'
$ChessBench = (& wsl.exe -d $Native.wsl_distribution --exec wslpath -a $ChessWindows).Trim()
wsl.exe -d $Native.wsl_distribution --exec $ChessPython -c "import jax, grain.python, apache_beam; assert jax.devices('gpu'); print(jax.devices('gpu'))"
if ($LASTEXITCODE -ne 0) { throw 'Moi truong Searchless Linux chua san sang.' }
wsl.exe -d $Native.wsl_distribution --exec $ChessPython -B "$LinuxRoot/$Paper/Searchless_Chess/run_original.py" run --preset paper --stage train --game Chess --case 270M --seed $Seed --dataset $ChessBench --device cuda
```

Fit offline của bản project dùng cùng pipeline. Có thể dùng checkpoint `trained_action_value` sinh ra ở trên để đánh giá lại bằng bản project, hoặc gọi riêng `run_project.py` với `--stage train` khi cần một lượt fit độc lập.

**Đánh giá checkpoint vừa fit.** Khi được hỏi, dán đường dẫn Windows đến thư mục `trained_action_value` chứa `.paper-trained.json`.

```powershell
$Trained = Read-Host 'Dan duong dan Windows toi thu muc trained_action_value'
foreach ($Mode in 'original', 'project') {
    & $Py -B "$Paper/Searchless_Chess/run_$Mode.py" run --preset paper --stage puzzles --game Chess --case 270M --checkpoint $Trained --seed $Seed --win-score
    if ($LASTEXITCODE -ne 0) { break }
}
```

**Tournament.** Chuẩn bị checkout Linux của tác giả ở revision `90ae0e6b121673fc3079aaeffa047580bb600c0a`, gồm thư mục `src`, `data/eco_openings.pgn`, Stockfish, Lc0 và các checkpoint 9M, 136M, 270M. Runner yêu cầu binary tại `Stockfish/src/stockfish`, `lc0/build/release/lc0` và mạng Lc0 `768x15x24h-t82-swa-7464000.pb` trong `lc0/build/release`. Tải `eco_openings.pgn` từ [kho dữ liệu của tác giả](https://storage.googleapis.com/searchless_chess/data/eco_openings.pgn) vào thư mục `data` của checkout. Đặt BayesElo theo hướng dẫn để tạo ratings. Chọn một checkout tournament chưa có `data/tournament_games.pgn` cho mỗi lượt. [Cài engine và chạy tournament](https://github.com/google-deepmind/searchless_chess#tournament-elo)

```powershell
$ChessPython = Read-Host 'Dan duong dan Linux toi Python Searchless'
$League = Read-Host 'Dan duong dan Linux toi checkout tournament'
$BayesElo = Read-Host 'Dan duong dan Linux toi executable bayeselo'
wsl.exe -d $Native.wsl_distribution --exec $ChessPython -B "$LinuxRoot/$Paper/Searchless_Chess/run_original.py" run --preset paper --stage tournament --game Chess --case 270M --seed $Seed --checkout $League --aux $BayesElo
```

Để chạy bản project của tournament, dùng checkout dành riêng cho lượt đó và đổi `run_original.py` thành `run_project.py`. Một lượt tournament preset `paper` dùng cấu hình 200 ván của runner. Mở `tournament.pgn` và `bayeselo.log` trong thư mục output.

### 8.4 Polygames original với 8 GPU

Cài driver NVIDIA trên Windows cho WSL 2. Cần một môi trường Python **trong Ubuntu** nhận đủ 8 GPU CUDA, có PyTorch tương thích và build được Polygames C++/JNI. PyTorch CPU ở bước 3 vẫn phục vụ các phần CPU của lô chính. [CUDA trên WSL](https://docs.nvidia.com/cuda/wsl-user-guide/) · [Các bản PyTorch theo CUDA](https://pytorch.org/get-started/previous-versions/)

Trong PowerShell 7, dán lệnh sau để chuẩn bị checkout Linux đã pin và Ludii 1.1.6.

```powershell
wsl.exe -d $Native.wsl_distribution --cd $LinuxRoot --exec $Native.python -B -c 'from pathlib import Path; from Baseline_Model.Polygames_Transfer_Reproduction.reproduce import prepare; print(prepare(Path.home() / ".cache/hgnn-boardgame/polygames-paper"))'
```

Build checkout vừa in bằng PyTorch CUDA và JNI theo [hướng dẫn Polygames của dự án](Baseline_Model/Polygames_Transfer_Reproduction/README.md). Revision phải là `eb5390e57cc38e5287bf6dcfb420308a5995d194`. Bản vá tương thích Torch 2.8 của dự án nằm trong [polygames-build.patch](repro/paper_suite/polygames-build.patch). Dùng Python hoặc wrapper đã được kiểm chứng có thể import `tube` và `pypolygames` từ checkout đó. Nếu cần, wrapper cài `JAVA_HOME`, đường dẫn thư viện JNI và thư mục extension C++ trước khi gọi Python. [Cài đặt mã tác giả](https://github.com/facebookarchive/Polygames#installation)

Sau khi build, dán khối dưới đây. Chỉ cấu hình launcher khi test mở module và nhìn thấy đủ GPU đi qua.

```powershell
$Checkout = Read-Host 'Dan duong dan Linux toi checkout Polygames da build'
$CudaPython = Read-Host 'Dan duong dan Linux toi Python hoac wrapper CUDA cua Polygames'
$Revision = (& wsl.exe -d $Native.wsl_distribution --exec git -C $Checkout rev-parse HEAD).Trim()
if ($LASTEXITCODE -ne 0 -or $Revision -ne 'eb5390e57cc38e5287bf6dcfb420308a5995d194') { throw 'Checkout Polygames sai revision.' }
wsl.exe -d $Native.wsl_distribution --cd $Checkout --exec $CudaPython -B -c "import torch, tube; from pypolygames.env_creation_helpers import create_game; assert torch.cuda.device_count() >= 8; print(torch.cuda.device_count())"
if ($LASTEXITCODE -ne 0) { throw 'Python Polygames chua nhan du extension hoac 8 GPU.' }
$Native.polygames_python = $CudaPython
$Native.polygames_checkout = $Checkout
$Native | ConvertTo-Json | Set-Content -LiteralPath $NativeFile -Encoding utf8NoBOM
pwsh -NoProfile -ExecutionPolicy RemoteSigned -File .\run-paper-suite.ps1 -Check -Models Polygames -WinScore
pwsh -NoProfile -ExecutionPolicy RemoteSigned -File .\run-paper-suite.ps1 -Models Polygames -WinScore
```

Đọc `experiment.json` trong nhánh original để xem các pha nguồn, scratch, zero-shot, fine-tune và đối chứng 40 giờ. Từ Windows CPU có thể chạy Polygames project. Muốn chạy nhánh đó riêng, dùng lệnh sau.

```powershell
& $Py -B "$Paper/Polygames/run_project.py" run --preset paper --stage all --game Hex --source-size 7 --target-size 9 --seed $Seed --win-score
```

### 8.5 GraphAra, huấn luyện Go phân tán và các trường hợp thiếu cầu nối

**GraphAra.** Cần checkout Linux đã build C++ HexAra với các tài nguyên MoHex theo mã tác giả. Sau khi môi trường đó sẵn sàng, chọn `graphara-generator` hoặc `graphara-trainer` cho pha cần chạy. Đây là các pha riêng với Rainbow. [Mã nghiên cứu GNN-Hex](https://github.com/yannikkellerde/GNN_Hex/tree/f24a9511963aa5a8599c33c089916a01494df158)

```powershell
$GraphAra = Read-Host 'Dan duong dan Linux toi checkout GraphAra da build'
wsl.exe -d $Native.wsl_distribution --exec $Native.python -B "$LinuxRoot/$Paper/GNN_Hex/run_original.py" run --preset paper --stage graphara-generator --game Hex --seed $Seed --checkout $GraphAra
```

**Go Adversary.** Lượt đấu ở ngân sách chính đã nằm trong bước 4. Tạo toàn bộ victimplay và fit đối thủ tấn công cần pipeline phân tán và curriculum gốc. Hiện `run_original.py` chặn hai stage đó ở preset `paper`. [Pipeline của tác giả Go Attack](https://github.com/AlignmentResearch/go_attack/tree/a12008625445fb7a123d0d02cebbd11d6d416fd8)

**Xiangqi và Dragonchess.** Pikafish 2026-09-06 là đối thủ Xiangqi đã đăng ký. Tạo WinScore với nó cần một policy có không gian nước đi và luật Xiangqi tương thích. Các runner trong hướng dẫn hiện chưa cung cấp policy đó. Dragonchess project thiếu trọng tài ba tầng, còn Dragonchess original chạy được bằng trọng tài của tác giả trong lô mặc định.

## 9. Khi một bước bị lỗi

| Hiện tượng | Làm tiếp |
| --- | --- |
| PowerShell báo không thấy `git`, `py` hoặc `pwsh` | Đóng cửa sổ, mở lại từ Start rồi kiểm tra các phiên bản ở bước 2. |
| `setup-paper-suite.ps1` báo Java hoặc `jvm.dll` | Dùng khối `-JavaHome` ở bước 3.1. |
| WSL không tìm thấy Ubuntu hoặc hiện WSL 1 | Xem `wsl --list --verbose`. Dùng đúng tên bản Ubuntu, rồi làm bước 2 để bật WSL 2. |
| Lỗi trong lúc tải asset | Chạy lại đúng lệnh cài ở bước 3 sau khi kết nối ổn định. Bộ cài kiểm tra SHA-256 của dữ liệu đã có. |
| Lô dừng giữa chừng | Mở thư mục `outputs` của lượt đó, giữ checkpoint và log. Chạy lại mô hình cần thiết bằng `-Models` để tạo thư mục mới, rồi chạy bộ gom ở bước 5. |
| Có W/D/L nhưng cột nAUC trống | Xem `environment_steps`, số checkpoint và trạng thái từng ván trong `win_score.json`. Phép đo một checkpoint, fit offline hoặc ván lỗi có thể không tạo được đường cong. |

Khi chia sẻ kết quả, gửi commit đã ghi ở bước 3, thư mục `results` cần đối chiếu, cùng `run.json` và log giai đoạn tương ứng trong `outputs`. Như vậy người đọc biết chính xác seed, luật, đối thủ, ngân sách và phần nào đã hoàn tất.
