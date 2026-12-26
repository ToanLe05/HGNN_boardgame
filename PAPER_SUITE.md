# Chạy lại thí nghiệm Paper Architectures trên Windows mới

Làm lần lượt **bước 1–5**. Mỗi khối lệnh ghi rõ cửa sổ để dán. Sau khi dán, bấm **Enter** nếu dòng cuối chưa chạy. Chờ cửa sổ chạy xong và trả lại dấu nhắc trước khi sang khối tiếp theo.

Lô chính gọi các tệp `run_original.py` và `run_project.py` với preset `paper`, tức ngân sách đầy đủ mà từng runner hỗ trợ. Lô có chín baseline, lưu cấu hình và số liệu gốc, rồi tổng hợp win score và nAUC. Một số phần của bài báo cần chuẩn bị riêng. Xem [bảng từng baseline](#7-các-baseline-và-phạm-vi-tái-lập) trước khi lên lịch chạy.

- Cần **Windows 11 hoặc Windows 10 hỗ trợ WSL 2**, máy **x64 có AVX2**, Internet, quyền quản trị để cài công cụ và bật ảo hóa. Chừa chỗ trên cả ổ đặt repo lẫn ổ chứa Ubuntu. Checkpoint và log sẽ lớn dần trong lúc chạy. [Yêu cầu cài WSL](https://learn.microsoft.com/windows/wsl/install)
- Máy Windows thông thường chạy được phần CPU của lô. ChessBench train cần khoảng **1,1 TB riêng cho dữ liệu**. Polygames original cần **8 GPU CUDA** và runtime đã build. Các điều kiện của GraphAra, Atari original và Go Adversary train ở [bước 8](#8-chạy-các-phần-cần-chuẩn-bị-riêng).

## 1. Cài công cụ trên Windows

Bấm **Start**, gõ **Windows PowerShell**, bấm chuột phải và chọn **Run as administrator**. Bấm **Yes** khi Windows hỏi. Dán dòng sau.

```powershell
winget --version
```

Nếu hiện số phiên bản, dán khối tiếp theo trong cùng cửa sổ. Nếu Windows báo không có `winget`, mở **Microsoft Store**, cài hoặc cập nhật **App Installer**, rồi mở lại Windows PowerShell. [Cài WinGet của Microsoft](https://learn.microsoft.com/windows/package-manager/winget/)

```powershell
winget install --id Git.Git --exact --source winget --architecture x64 --accept-source-agreements --accept-package-agreements
winget install --id Microsoft.PowerShell --exact --source winget --architecture x64 --accept-source-agreements --accept-package-agreements
winget install --id Python.Python.3.12 --exact --source winget --architecture x64 --accept-source-agreements --accept-package-agreements
winget install --id EclipseAdoptium.Temurin.21.JDK --exact --source winget --architecture x64 --accept-source-agreements --accept-package-agreements
```

Bốn gói lần lượt là Git, PowerShell 7, Python 3.12 và Java 21. Nếu máy chặn WinGet, cài từng gói từ trang chính thức. Với trình cài Python, chọn bản **3.12 x64** và giữ tùy chọn **Python Launcher** để có lệnh `py`. [Git for Windows](https://git-scm.com/download/win) · [PowerShell 7](https://learn.microsoft.com/powershell/scripting/install/installing-powershell-on-windows) · [Python 3.12](https://www.python.org/downloads/windows/) · [Temurin JDK 21](https://adoptium.net/temurin/releases/?version=21)

## 2. Cài Ubuntu trong Windows

Trong **Windows PowerShell mở với quyền quản trị**, dán dòng này.

```powershell
wsl --install -d Ubuntu-24.04
```

Nếu Windows yêu cầu khởi động lại, khởi động lại rồi tiếp tục. Nếu tải đứng ở 0%, chạy `wsl --install --web-download -d Ubuntu-24.04`. [Cách cài Ubuntu trong WSL](https://learn.microsoft.com/windows/wsl/install)

1. Bấm **Start → Ubuntu 24.04**. Lần đầu, Ubuntu yêu cầu tạo tên tài khoản và mật khẩu riêng. Lúc gõ mật khẩu, màn hình sẽ không hiện ký tự.
2. Trong **cửa sổ Ubuntu**, dán hai dòng. Nếu `sudo` hỏi mật khẩu, nhập mật khẩu Ubuntu vừa đặt.

```bash
sudo apt-get update
sudo apt-get install -y git curl ca-certificates bzip2 python3-venv
```

3. Bấm **Start → PowerShell 7**. Từ đây, khối có nhãn `powershell` chạy trong **PowerShell 7**. Khối `bash` chạy trong **Ubuntu**. Dán khối kiểm tra sau trong PowerShell 7.

```powershell
git --version
pwsh --version
py -3.12 -c "import struct, sys; print(sys.version, 8 * struct.calcsize('P'), 'bit')"
wsl --list --verbose
```

Bạn sẽ thấy Python **3.12**, **64 bit** và dòng `Ubuntu-24.04` có `VERSION` bằng `2`. Nếu đang là `1`, chạy `wsl --set-version Ubuntu-24.04 2`. [Các lệnh quản lý WSL](https://learn.microsoft.com/windows/wsl/basic-commands)

## 3. Tải repo và cài đúng môi trường

**Tải lần đầu.** Dán khối dưới đây trong **PowerShell 7**. Khi có câu hỏi, bấm **Enter** để dùng thư mục đề xuất dưới tài khoản Windows hoặc nhập đường dẫn trên ổ nhiều chỗ hơn, ví dụ `D:\HGNN-lab`. Git sẽ tạo thư mục con `HGNN_boardgame`.

```powershell
$Lab = Read-Host 'Nhap thu muc chua du an, hoac Enter de dung HGNN-lab trong thu muc ca nhan'
if (-not $Lab) { $Lab = Join-Path $env:USERPROFILE 'HGNN-lab' }
New-Item -ItemType Directory -Path $Lab -Force | Out-Null
Set-Location -LiteralPath $Lab
git clone https://github.com/ToanLe05/HGNN_boardgame.git
if ($LASTEXITCODE -ne 0) { throw 'Clone loi. Xem dong bao loi o ngay phia tren.' }
Set-Location -LiteralPath .\HGNN_boardgame
git rev-parse --short HEAD
```

**Đã có repo.** Mở thư mục `HGNN_boardgame` trong File Explorer, gõ `pwsh` vào thanh địa chỉ rồi bấm **Enter**. Trong cửa sổ vừa mở, chạy `git pull --ff-only` và `git rev-parse --short HEAD`. Ghi lại mã commit in ra để nhận biết đúng phiên bản khi so kết quả.

Dán tiếp trong **PowerShell 7 ở thư mục repo**. Nếu ở bước 2, Ubuntu hiện tên khác, dùng đúng tên đó ở sau `-WslDistribution`.

```powershell
pwsh -NoProfile -ExecutionPolicy RemoteSigned -File .\setup-paper-suite.ps1 -WslDistribution Ubuntu-24.04 -WinScore
```

Lệnh tạo `.venv`, cài thư viện Windows, dựng Graph-Tool/PyTorch và KataGo của tác giả trong WSL, rồi kiểm tra các runner. `-WinScore` cài thêm **Stockfish 19**, **KataGo 1.18.1 g170e-b15** và runtime cần cho panel. Ludii 1.3.14 được cài cho Hex và GameOfY. **Random** và **UCT** dùng mã của repo. Chờ dòng `[READY]`. Lần đầu cần tải gói và biên dịch nên cửa sổ có thể bận khá lâu. [Checksum các tài nguyên](Baseline_Model/FixedOpponents/assets.json) · [Danh sách đối thủ cố định](Baseline_Model/FixedOpponents/roster.json)

Nếu báo không tìm thấy Java, xác nhận Temurin 21 đã cài rồi đóng và mở lại PowerShell 7. Nếu Java được cài ở nơi khác, dùng khối này và dán đường dẫn **thư mục JDK**, thư mục có `bin\server\jvm.dll`.

```powershell
$JavaHome = Read-Host 'Nhap thu muc cua JDK 21'
pwsh -NoProfile -ExecutionPolicy RemoteSigned -File .\setup-paper-suite.ps1 -WslDistribution Ubuntu-24.04 -WinScore -JavaHome $JavaHome
```

## 4. Chạy lô paper và chấm đối thủ

Trong **PowerShell 7 ở thư mục repo**, dán lệnh kiểm tra. Lệnh này kết thúc sau khi kiểm tra môi trường và kế hoạch của các runner.

```powershell
pwsh -NoProfile -ExecutionPolicy RemoteSigned -File .\run-paper-suite.ps1 -Check -WinScore
```

Khi có `[READY]`, dán khối chạy lô. Dòng `[BLOCKED] Polygames/original` trên máy CPU là thông báo cần cấu hình thêm ở [mục 8.4](#84-polygames-original-trên-máy-8-gpu). Lô tiếp tục chạy các phần đủ điều kiện.

```powershell
pwsh -NoProfile -ExecutionPolicy RemoteSigned -File .\run-paper-suite.ps1 -WinScore
```

Giữ cửa sổ mở, cắm nguồn và để máy thức trong lúc chạy. Với seed mặc định `1729`, lô chạy ngân sách `paper` và dùng **100 ván cho mỗi đối thủ tại mỗi checkpoint** ở panel chuẩn. Giao thức đánh giá của tác giả có số ván riêng. Một số phần có thể mất nhiều ngày. `[RUN]` báo phần đang chạy. Lô chạy đến bảng trạng thái cuối, trong đó mỗi bước có đường dẫn hoặc lý do còn thiếu.

Muốn chạy riêng một baseline với cùng ngân sách và seed, dùng tên thư mục ở bảng bước 7. Hai ví dụ sau là hai lượt độc lập. Dán khối tương ứng với phần muốn chạy.

```powershell
pwsh -NoProfile -ExecutionPolicy RemoteSigned -File .\run-paper-suite.ps1 -Models GNN_Hex -WinScore
```

```powershell
pwsh -NoProfile -ExecutionPolicy RemoteSigned -File .\run-paper-suite.ps1 -Models Ludii_Hyper_Agents -LudiiProjectGame GameOfY -WinScore
```

## 5. Mở kết quả

Cuối mỗi lô, PowerShell in đường dẫn sau `Output:` và `Results:`. Mở thư mục sau `Results:` trước. Dán khối sau nếu muốn mở bằng File Explorer.

```powershell
$Report = Get-ChildItem -LiteralPath .\results\paper_reproduction -Directory |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
if ($Report) { Invoke-Item -LiteralPath $Report.FullName }
```

| Tệp hoặc thư mục | Đọc để biết |
| --- | --- |
| `suite_status.csv` | Bước nào đã xong (`OK`), lỗi (`FAIL`), đang thiếu điều kiện (`BLOCKED`) hoặc được bỏ qua (`SKIP`). |
| `runs.csv` | Đường dẫn `run.json`, seed, trạng thái và ghi chú win score của từng lượt. |
| `paper_metrics.json` | Số liệu từng stage mà runner thu được theo cấu hình đang chạy. Đối chiếu `differences_from_paper` khi báo cáo. |
| `win_score.csv` | Điểm thắng/hòa/thua theo đối thủ và checkpoint. Mở bằng Excel nếu có hoặc bằng trình đọc CSV. |
| `nauc_actions.csv` | nAUC, số nước đầu/cuối và tên PNG theo từng series. |
| `nauc_common.csv` | nAUC trên cùng khoảng nước của những series có cùng seed, game, bàn, đối thủ và lịch chấm. Cột `plot` chỉ hình so sánh. |
| `plots\` | Tệp PNG. `curve-*.png` cho từng series, `comparison-*.png` cho các series đủ điều kiện so sánh. |
| `outputs\paper_reproduction\paper-…\` | Dữ liệu gốc, `run.json`, log, checkpoint, và bảng hoặc tệp riêng như `puzzles.json`, `swiss.json` và `tournament.pgn`. |

Các tệp tổng hợp ở `results\paper_reproduction\paper-…\`. Các lệnh chạy riêng ở bước 8 cũng sinh `run.json` trong `outputs`. Sau khi chạy riêng, hoặc khi lô bị gián đoạn, dán dòng dưới đây trong **PowerShell 7** để gom lại các lượt `paper` đã có. Kết quả mới nằm trong một thư mục `summary-…`.

```powershell
.\.venv\Scripts\python.exe -B -X utf8 .\repro\paper_suite\export_results.py
```

## 6. Win score và nAUC của các paper runner

- **Trục ngang `environment_steps`** đếm nước tương tác thật với trọng tài trong pha huấn luyện của series. Mẫu học offline, lượt tìm kiếm, bước cập nhật và ván đánh giá có cách đếm riêng.
- **Trục dọc `score`** là `(thắng + 0,5 × hòa) / số ván kết thúc` khi lịch chấm hoàn tất. `evaluation_candidate_moves` đếm nước do baseline chọn trong ván đánh giá, sau khai cuộc. `evaluation_steps` đếm nước của cả hai bên sau khai cuộc. Lịch chấm có ván lỗi hoặc chạm giới hạn có `completed_score` cho các ván đã kết thúc và để trống `score`.
- **nAUC theo nước** là diện tích dưới đường điểm chia cho độ dài khoảng nước. Một checkpoint đủ để có win score. Cần ít nhất hai mốc có số nước đã đo và đủ điểm để tính nAUC. Trong `nauc_common.csv`, exporter chỉ dùng lượt hoàn tất và cắt về đoạn chung của các đường đủ điều kiện. Một CSV chỉ có dòng tiêu đề nghĩa là chưa có nhóm so sánh phù hợp.
- **Đối thủ** phụ thuộc game và luật của runner. Panel chuẩn dùng Random, UCT và đối thủ trong roster, ví dụ Stockfish cho Chess, KataGo cho Go, Ludii MC-GRAVE cho Hex và GameOfY. Đối thủ, bàn, khai cuộc, cấu hình tìm kiếm và từng ván nằm trong `win_score.json` và `win_score_games\`. Pikafish 2026-09-06 là đối thủ Xiangqi. Hai loại runner trong hướng dẫn hiện thiếu policy Xiangqi tương thích để tạo số liệu đối đầu với Pikafish.

## 7. Các baseline và phạm vi tái lập

| Tên dùng với `-Models` | `run_original.py` | `run_project.py` | Kết quả cần xem |
| --- | --- | --- | --- |
| `Searchless_Chess` | Checkpoint 9M trên đủ 10.000 puzzle. Train ChessBench và tournament chạy ở mục 8.3. | Puzzle và panel trên luật Chess của dự án. Fit dùng cùng dữ liệu offline. | `puzzles.json`, `holdout.json` sau khi fit, `tournament.pgn` và `bayeselo.log` sau khi đấu. Checkpoint đơn cho win score. |
| `AlphaViT` | Othello 6×6 → 8×8, preset 3.000 vòng, MCTS và AdamW. | Cùng transfer với trọng tài Othello của dự án. | `schedule_*_learning.json`, paired MCTS và nAUC theo nước bootstrap/self-play. |
| `GNN_Hex` | Đánh giá GNN/FCN phát hành và Rainbow GNN-S 200 triệu frame trên trọng tài Shannon. GraphAra chạy riêng. | Kiểm tra checkpoint và huấn luyện GNN-S với trọng tài Hex không swap. | `author_checkpoint_evaluation.json`, `native_checkpoint_games.json`, log Rainbow, win score và nAUC ở các mốc frame đo được. |
| `Go_Adversary` | 1.000 ván main matchup cyclic–CP505, 600 lượt tìm kiếm của adversary trong cấu hình tác giả. | Match và self-play Go 19×19 từ checkpoint phát hành, dùng luật dự án. | `author-games.json`, SGF, `project-games.jsonl` và win score của checkpoint có sẵn. Full victimplay/fit cần pipeline phân tán. |
| `Ludii_Hyper_Agents` | Hai RF 150 cây, tách track giữ lại, đấu UCT theo Java của tác giả. | Lô `-WinScore` fit và đấu riêng Qubic, GameOfY và Hex. GameOfY/Hex chấm với Ludii MC-GRAVE. | `split.json`, `evaluation/games.csv`, `groups.csv`, `evaluation/report.json`. RF học offline. |
| `KLENT` | PGX Go 9×9 theo budget trainer phát hành, một tỷ nước simulator. | Launcher dùng đúng `final.keras` từ lượt original cùng seed sau khi kiểm tra SHA-256, rồi chơi Go native. | `author_klent.log`, `final.keras`, `selfplay.json`. Lượt train PGX có đường điểm theo nước đã đo. |
| `Dragonchess_CMAES` | Fit và Swiss 50 vòng. Thiết lập CMA-ES không ghi đủ trong bài được lưu ở `fit/protocol.json`. | Cần trọng tài Dragonchess ba tầng. Hiện chưa có cầu nối native. | `fit/training.json`, `swiss/swiss.json`, win score với Random, Jackman, Gygax. |
| `Polygames` | Hex 7×7 → 9×9, 20 giờ mỗi pha chính, 8 GPU, 300 ván đánh giá × 800 rollout. Mục 8.4 chuẩn bị runtime. | Hex 7×7 → 9×9, PUCT và ngân sách huấn luyện của repo trên luật Hex có swap. | `experiment/experiment.json`, log C++ và đối chứng scratch ở original. `zero_vs_scratch.json`, `fine_vs_scratch.json` và nAUC trong project. |
| `GRUSM_ESP` | Tám game Atari, Python 2 và ALE/FIFO nguyên bản. Cần tài nguyên tác giả và ROM có quyền dùng. | Tiến hóa Othello 6×6 → 8×8, 200 thế hệ, quần thể 100, 5 lượt mỗi ứng viên. | Atari dùng episodic return. Project có `source.json`, `scratch.json`, `transfer.json`, `random_source.json` và nAUC. |

`OK` xác nhận **bước trong tên hàng** đã hoàn tất. Đọc cột `Detail` và `stages` trong `run.json` để biết đã fit mới, đánh giá checkpoint có sẵn hay hoàn thành cả hai. Polygames original báo metric theo thời gian và match scratch. Log hiện chưa cung cấp đủ mốc nước huấn luyện để dựng nAUC action-based cho nhánh đó.

## 8. Chạy các phần cần chuẩn bị riêng

Các khối trong mục 8 vẫn dùng `paper`. Có thể chạy đúng mục cần thiết trên máy đủ tài nguyên, rồi xuất báo cáo bằng lệnh ở bước 5. Mỗi lần mở cửa sổ **PowerShell 7** mới tại repo, dán khối chuẩn bị này trước khi dùng các biến bên dưới.

```powershell
$Py = Join-Path (Get-Location).Path '.venv\Scripts\python.exe'
$Paper = 'Baseline_Model/Paper_Architectures'
$Seed = 1729
$NativeFile = '.venv\tools\paper-native.json'
$Native = Get-Content -LiteralPath $NativeFile -Raw | ConvertFrom-Json
$Windows = Get-Content -LiteralPath '.venv\tools\paper-suite.json' -Raw | ConvertFrom-Json
$env:JAVA_HOME = $Windows.java_home
$Distro = $Native.wsl_distribution
$LinuxRepo = (& wsl.exe -d $Distro --exec wslpath -a (Get-Location).Path).Trim()
$LinuxHome = (& wsl.exe -d $Distro --exec printenv HOME).Trim()
if (-not $LinuxRepo -or -not $LinuxHome) { throw 'Chua tim thay thu muc repo hoac tai khoan trong Ubuntu.' }
```

### 8.1 AlphaViT và Rainbow ngoài cấu hình chính

Lô chính đã chạy AlphaViT transfer và Rainbow GNN-S. Nếu cần thêm các biến thể công bố, chạy từng khối trong **PowerShell 7**. AlphaViT `multi` dùng Connect4, Gomoku và Othello từ mã tác giả. Panel bổ sung của nhánh này có cầu nối cho Othello.

```powershell
$Compiler = Join-Path (Get-Location).Path '.venv\tools\tcc\tcc.exe'
foreach ($Mode in 'original', 'project') {
    foreach ($Case in 'single', 'deep') {
        & $Py -B "$Paper/AlphaViT/run_$Mode.py" run --preset paper --stage all --case $Case --game Othello --target-size 8 --seed $Seed --compiler $Compiler --win-score
        if ($LASTEXITCODE -ne 0) { throw "AlphaViT $Mode $Case bao loi. Xem run.json." }
    }
}
& $Py -B "$Paper/AlphaViT/run_original.py" run --preset paper --stage all --case multi --game Othello --seed $Seed --compiler $Compiler --win-score
```

Khối Rainbow sau đánh giá cặp lớn đã phát hành, rồi train thêm GNN-L, FCN-S và FCN-L theo cấu hình 200 triệu frame mỗi lượt. Mốc cố định `--win-score` trong trainer hiện có cho GNN-S/L. Các lượt FCN lấy số liệu huấn luyện và đối chứng của Rainbow.

```powershell
wsl.exe -d $Distro --cd $LinuxRepo --exec /usr/bin/env MPLBACKEND=Agg $Native.python -B "$LinuxRepo/$Paper/GNN_Hex/run_original.py" run --preset paper --stage original-eval --case gnn-l --game Hex --seed $Seed --win-score
if ($LASTEXITCODE -ne 0) { throw 'Danh gia GNN-L original bao loi.' }
foreach ($Mode in 'original', 'project') {
    foreach ($Case in 'gnn-l', 'fcn-s', 'fcn-l') {
        wsl.exe -d $Distro --cd $LinuxRepo --exec /usr/bin/env MPLBACKEND=Agg $Native.python -B "$LinuxRepo/$Paper/GNN_Hex/run_$Mode.py" run --preset paper --stage train --case $Case --game Hex --seed $Seed --win-score
        if ($LASTEXITCODE -ne 0) { throw "Rainbow $Mode $Case bao loi. Xem run.json." }
    }
}
```

### 8.2 Chạy riêng GameOfY hoặc Hex với Ludii MC-GRAVE

Lô chính `-WinScore` đã chạy cả hai track. Khối dưới chỉ chạy bản **project** của Hyper-Agents cho GameOfY. Muốn chạy Hex, đổi riêng `GameOfY` thành `Hex`. Lệnh fit lại sau khi tách track đánh giá, rồi chạy cả đánh giá native và panel.

```powershell
& $Py -B "$Paper/Ludii_Hyper_Agents/run_project.py" run --preset paper --stage all --game GameOfY --seed $Seed --win-score --score-opponent Random --score-opponent UCT --score-opponent 'Ludii MC-GRAVE'
```

GameOfY dùng biến thể có trong archive ghép cặp của repo. Đọc `board` trong `win_score.json` để xác nhận cỡ bàn trước khi so với lượt GameOfY khác. Dữ liệu fit của RF là offline nên cột nước huấn luyện có thể trống.

### 8.3 Searchless Chess đầy đủ

Bước 4 đã chạy puzzle 9M. Phần này thêm các checkpoint phát hành, huấn luyện ChessBench và giải đấu Elo. Có thể thực hiện từng phần độc lập.

#### A. Chấm checkpoint phát hành 136M và 270M

Dán trong **PowerShell 7**. Mỗi chế độ bắt đầu với trọng số tác giả qua bộ nhớ đệm của runner.

```powershell
foreach ($Mode in 'original', 'project') {
    foreach ($Size in '136M', '270M') {
        & $Py -B "$Paper/Searchless_Chess/run_$Mode.py" run --preset paper --stage puzzles --game Chess --case $Size --seed $Seed --win-score
        if ($LASTEXITCODE -ne 0) { throw "Searchless $Mode $Size bao loi. Xem run.json." }
    }
}
```

#### B. Tạo môi trường Searchless trong Ubuntu

Trong **Ubuntu**, dán khối sau. Môi trường riêng giữ đúng phiên bản JAX, Grain và Beam cho ChessBench. Bản CPU dùng được để mở checkpoint và chạy tournament.

```bash
(
set -e
ChessEnv="$HOME/.cache/hgnn-boardgame/searchless-paper"
python3 -m venv "$ChessEnv"
"$ChessEnv/bin/python" -m pip install \
  numpy==2.2.6 scipy==1.15.3 pandas==2.2.3 \
  jax==0.4.38 jaxlib==0.4.38 dm-haiku==0.0.13 jaxtyping==0.2.38 \
  chex==0.1.90 optax==0.2.4 orbax-checkpoint==0.11.5 \
  chess==1.11.2 grain==0.2.8 apache-beam==2.67.0 absl-py==2.3.1
"$ChessEnv/bin/python" -c 'import apache_beam, grain.python, jax; print(jax.__version__)'
)
```

Để huấn luyện, cài driver NVIDIA có hỗ trợ WSL **trên Windows**, sau đó trong **Ubuntu** cài phần bổ sung CUDA và kiểm tra JAX nhìn thấy GPU. Chờ dòng có `CudaDevice` hoặc `GpuDevice`. [CUDA trên WSL](https://docs.nvidia.com/cuda/wsl-user-guide/) · [Cài JAX với CUDA](https://docs.jax.dev/en/latest/installation.html)

```bash
(
set -e
ChessPy="$HOME/.cache/hgnn-boardgame/searchless-paper/bin/python"
"$ChessPy" -m pip install 'jax[cuda12]==0.4.38'
JAX_PLATFORMS=cuda "$ChessPy" -c 'import jax; print(jax.devices())'
)
```

#### C. Tải ChessBench và train

Chuẩn bị ổ đủ chỗ cho khoảng **1,1 TB dữ liệu** cộng checkpoint. Trong **Ubuntu**, dán khối đầu và nhập đường dẫn Windows trên ổ đủ chỗ, ví dụ `E:\ChessBench`. Dòng `df -h` cho biết cột `Avail` còn bao nhiêu. [Dữ liệu ChessBench của tác giả](https://github.com/google-deepmind/searchless_chess#downloading-the-datasets)

```bash
read -r -p 'Nhap duong dan Windows toi thu muc ChessBench: ' CHESSBENCH_WIN
CHESSBENCH=$(wslpath -a "$CHESSBENCH_WIN")
mkdir -p "$CHESSBENCH/train" "$CHESSBENCH/test"
df -h "$CHESSBENCH"
```

Trong **cùng cửa sổ Ubuntu**, dán khối tải dưới đây. Nếu mạng gián đoạn, dán lại khối đó. File hoàn tất được giữ lại. Dòng cuối phải in `2148`.

```bash
(
set -eu
: "${CHESSBENCH:?Chay khoi chon thu muc ChessBench truoc.}"
base=https://storage.googleapis.com/searchless_chess/data
for ((i=0; i<2148; i++)); do
    printf -v shard 'action_value-%05d-of-02148_data.bag' "$i"
    target="$CHESSBENCH/train/$shard"
    if [[ ! -s "$target" ]]; then
        curl -fL --retry 4 "$base/train/$shard" -o "$target.part"
        mv -- "$target.part" "$target"
    fi
done
target="$CHESSBENCH/test/action_value_data.bag"
if [[ ! -s "$target" ]]; then
    curl -fL --retry 4 "$base/test/action_value_data.bag" -o "$target.part"
    mv -- "$target.part" "$target"
fi
find "$CHESSBENCH/train" -maxdepth 1 -name 'action_value-*-of-02148_data.bag' -size +0c | wc -l
)
```

Chuyển sang **PowerShell 7** đã đặt biến ở đầu bước 8. Dán khối huấn luyện. Nhập lại đúng thư mục Windows vừa tải. Cấu hình là model 270M, 10 triệu bước Adam, batch 4.096, đánh giá trên test Bagz công bố. Lặp cùng khối và đổi `$Mode = 'project'` nếu cần một lượt fit độc lập của bản project.

```powershell
$ChessPy = "$LinuxHome/.cache/hgnn-boardgame/searchless-paper/bin/python"
$ChessWindows = Read-Host 'Nhap duong dan Windows toi thu muc ChessBench chua train va test'
$ChessBench = (& wsl.exe -d $Distro --exec wslpath -a $ChessWindows).Trim()
$Mode = 'original'
wsl.exe -d $Distro --exec /usr/bin/env JAX_PLATFORMS=cuda $ChessPy -c 'import jax; print(jax.devices())'
if ($LASTEXITCODE -ne 0) { throw 'JAX CUDA chua san sang. Lam lai muc 8.3 B.' }
$TrainChess = 'set -e; ulimit -n 8192; export JAX_PLATFORMS=cuda; exec "$@"'
wsl.exe -d $Distro --cd $LinuxRepo --exec bash -c $TrainChess bash $ChessPy -B "$LinuxRepo/$Paper/Searchless_Chess/run_$Mode.py" run --preset paper --stage train --game Chess --case 270M --seed $Seed --dataset $ChessBench --device cuda
```

Lượt xong có `holdout.json` và thư mục `trained_action_value`. Dán khối sau trong **PowerShell 7** rồi nhập đường dẫn **Windows** của thư mục đó để đánh giá puzzle và panel Chess bằng trọng số vừa huấn luyện.

```powershell
$Trained = Read-Host 'Nhap duong dan Windows toi thu muc trained_action_value'
if (-not (Test-Path -LiteralPath (Join-Path $Trained '.paper-trained.json'))) { throw 'Thu muc checkpoint chua ghi xong hoac sai duong dan.' }
foreach ($Mode in 'original', 'project') {
    & $Py -B "$Paper/Searchless_Chess/run_$Mode.py" run --preset paper --stage puzzles --game Chess --case 270M --checkpoint $Trained --seed $Seed --win-score
    if ($LASTEXITCODE -ne 0) { throw "Danh gia checkpoint Searchless $Mode bao loi." }
}
```

#### D. Chạy giải đấu Elo

Lệnh dưới chuẩn bị **Stockfish 16**, **Lc0 v0.30.0**, mạng Lc0 `768x15x24h-t82-swa-7464000.pb`, BayesElo, khai cuộc ECO và ba checkpoint phát hành. Stockfish dùng trong panel ở bước 4 vẫn là Stockfish 19. Các bản engine được nêu để người đọc đối chiếu cấu hình Elo. Lc0 dùng OpenBLAS trong cách cài này. Trên CPU, giải đấu có thể mất nhiều thời gian. [Searchless tournament](https://github.com/google-deepmind/searchless_chess#tournament-elo) · [Lc0 v0.30.0](https://github.com/LeelaChessZero/lc0/tree/v0.30.0) · [BayesElo](https://www.remi-coulom.fr/Bayesian-Elo/)

Chạy trong **Ubuntu** sau mục 8.3 B. Khối này chuẩn bị dữ liệu và hai executable. Có thể chạy lại sau khi bị mất mạng.

```bash
sudo apt-get install -y build-essential meson ninja-build pkg-config zlib1g-dev libopenblas-dev unzip wget
(
set -euo pipefail
league="$HOME/.cache/hgnn-boardgame/searchless-league"
mkdir -p "$league"
cd "$league"
revision=90ae0e6b121673fc3079aaeffa047580bb600c0a
if [[ ! -d searchless_chess/.git ]]; then
    git clone https://github.com/google-deepmind/searchless_chess.git
fi
git -C searchless_chess checkout --detach "$revision"
if [[ ! -d Stockfish/.git ]]; then
    git clone --depth 1 --branch sf_16 https://github.com/official-stockfish/Stockfish.git
fi
if [[ ! -x Stockfish/src/stockfish ]]; then
    make -C Stockfish/src -j4 build ARCH=x86-64-avx2
fi
if [[ ! -d lc0/.git ]]; then
    git clone --depth 1 --branch v0.30.0 --recurse-submodules https://github.com/LeelaChessZero/lc0.git
fi
git -C lc0 submodule update --init --recursive
if [[ ! -x lc0/build/release/lc0 ]]; then
    (cd lc0 && ./build.sh)
fi
net=768x15x24h-t82-swa-7464000.pb
if [[ ! -s "lc0/build/release/$net" ]]; then
    curl -fL --retry 4 "https://storage.lczero.org/files/$net.gz" -o "$net.gz"
    gzip -dc "$net.gz" > "lc0/build/release/$net.part"
    mv -- "lc0/build/release/$net.part" "lc0/build/release/$net"
fi
if [[ ! -f BayesElo/Makefile ]]; then
    curl -fL --retry 4 https://www.remi-coulom.fr/Bayesian-Elo/bayeselo.tar.bz2 -o bayeselo.tar.bz2
    tar -xjf bayeselo.tar.bz2
fi
if [[ ! -x BayesElo/bayeselo ]]; then
    make -C BayesElo bayeselo
fi
mkdir -p assets checkpoints data
for size in 9M 136M 270M; do
    if [[ ! -d "checkpoints/$size/6400000/params" ]]; then
        if [[ ! -s "assets/$size.zip" ]]; then
            curl -fL --retry 4 "https://storage.googleapis.com/searchless_chess/checkpoints/$size.zip" -o "assets/$size.zip.part"
            mv -- "assets/$size.zip.part" "assets/$size.zip"
        fi
        unzip -qn "assets/$size.zip" -d checkpoints
    fi
    test -d "checkpoints/$size/6400000/params"
done
if [[ ! -s data/eco_openings.pgn ]]; then
    curl -fL --retry 4 https://storage.googleapis.com/searchless_chess/data/eco_openings.pgn -o data/eco_openings.pgn.part
    mv -- data/eco_openings.pgn.part data/eco_openings.pgn
fi
test -x Stockfish/src/stockfish && test -x lc0/build/release/lc0 && test -x BayesElo/bayeselo
printf '\n[READY] %s\n' "$league"
)
```

Sau khi hiện `[READY]`, dán khối tiếp theo trong **Ubuntu**. Khi được hỏi, nhập đường dẫn Windows của **thư mục repo**. Explorer hiển thị đường dẫn đó ở thanh địa chỉ. Mỗi chế độ có thư mục làm việc riêng để lưu PGN của giải. Tham số tournament của preset `paper` là 200 ván cho mỗi cặp theo vòng lặp của tác giả.

```bash
(
set -euo pipefail
read -r -p 'Nhap duong dan Windows toi repo HGNN_boardgame: ' REPO_WIN
Repo=$(wslpath -a "$REPO_WIN")
League="$HOME/.cache/hgnn-boardgame/searchless-league"
ChessPy="$HOME/.cache/hgnn-boardgame/searchless-paper/bin/python"
test -x "$ChessPy" && test -x "$League/BayesElo/bayeselo"
for mode in original project; do
    Work=$(mktemp -d "$League/$mode.XXXXXX")
    mkdir -p "$Work/src" "$Work/data"
    cp -a "$League/searchless_chess/src/." "$Work/src/"
    cp "$League/data/eco_openings.pgn" "$Work/data/"
    for asset in Stockfish lc0 checkpoints; do
        ln -s "$League/$asset" "$Work/$asset"
    done
    JAX_PLATFORMS=cpu "$ChessPy" -B "$Repo/Baseline_Model/Paper_Architectures/Searchless_Chess/run_$mode.py" run --preset paper --stage tournament \
        --game Chess --case 270M --seed 1729 --checkout "$Work" --aux "$League/BayesElo/bayeselo"
done
)
```

Sau khi xong, dùng `tournament.pgn` và `bayeselo.log` trong thư mục `outputs` của từng lượt. Phần Elo này có giao thức giải riêng. Panel Random/UCT/Stockfish nằm ở các lượt có `--win-score` của mục A hoặc C.

### 8.4 Polygames original trên máy 8 GPU

Phần project đã nằm trong lô chính. Đối với original, chuẩn bị **8 GPU NVIDIA nhìn thấy từ Ubuntu**, driver Windows cho WSL, **CUDA Toolkit 12.8** trong Ubuntu và đủ tài nguyên cho các pha huấn luyện tính theo giờ. Dùng gói toolkit của NVIDIA cho Ubuntu 24.04. Trong WSL, dùng driver do Windows cung cấp. [NVIDIA CUDA trên WSL](https://docs.nvidia.com/cuda/wsl-user-guide/) · [Bộ cài CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit-archive) · [Gói PyTorch CUDA 12.8](https://pytorch.org/get-started/previous-versions/)

Trên Ubuntu 24.04, dán khối này để cài đúng toolkit sau khi đã cài driver Windows.

```bash
(
set -e
deb=$(mktemp /tmp/hgnn-cuda-keyring.XXXXXX.deb)
curl -fL --retry 4 https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb -o "$deb"
sudo dpkg -i "$deb"
sudo apt-get update
sudo apt-get install -y cuda-toolkit-12-8
)
```

Trong **Ubuntu**, dán lệnh kiểm tra. Chỉ chuyển sang build nếu GPU hiện đủ và `nvcc` hiện bản 12.8.

```bash
/usr/lib/wsl/lib/nvidia-smi -L
/usr/local/cuda-12.8/bin/nvcc --version
```

Dán tiếp trong **Ubuntu**, nhập đường dẫn Windows tới repo khi được hỏi. Khối này cài Python CUDA riêng, lấy đúng Polygames ở revision `eb5390e57cc38e5287bf6dcfb420308a5995d194` và Ludii 1.1.6, rồi build C++/JNI. [Hướng dẫn build Polygames của dự án](Baseline_Model/Polygames_Transfer_Reproduction/README.md) · [Bản vá biên dịch với Torch 2.8](repro/paper_suite/polygames-build.patch)

```bash
sudo apt-get install -y build-essential cmake ninja-build pkg-config zlib1g-dev
(
set -euo pipefail
read -r -p 'Nhap duong dan Windows toi repo HGNN_boardgame: ' REPO_WIN
Repo=$(wslpath -a "$REPO_WIN")
Root="$HOME/.cache/hgnn-boardgame/polygames-paper"
mkdir -p "$Root"
python3 -m venv "$Root/cuda-venv"
Py="$Root/cuda-venv/bin/python"
"$Py" -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
"$Py" -m pip install numpy==2.2.6 pybind11==2.13.6 psutil tabulate termcolor
"$Py" -c 'import torch; count=torch.cuda.device_count(); print("CUDA devices:", count); assert count >= 8'
PYTHONPATH="$Repo" "$Py" -c 'from pathlib import Path; from Baseline_Model.Polygames_Transfer_Reproduction.reproduce import prepare; print(prepare(Path.home() / ".cache/hgnn-boardgame/polygames-paper"))'
Checkout="$Root/Polygames"
Patch="$Repo/repro/paper_suite/polygames-build.patch"
if ! git -C "$Checkout" apply --reverse --check "$Patch" 2>/dev/null; then
    git -C "$Checkout" apply "$Patch"
fi
export JAVA_HOME="$HOME/.cache/hgnn-boardgame/paper-suite-v1/native/lib/jvm"
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$JAVA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$JAVA_HOME/lib/server:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
test -x "$JAVA_HOME/bin/java"
PyBind=$("$Py" -m pybind11 --cmakedir)
PYTHONPATH="$Repo" "$Py" -c 'import sys; from Baseline_Model.Polygames_Transfer_Reproduction.reproduce import build; build(sys.argv[1], python=sys.executable, jobs=4, extra=("-DCMAKE_BUILD_TYPE=Release", "-Dpybind11_DIR=" + sys.argv[2]))' "$Checkout" "$PyBind"
cat > "$Root/hgnn-polygames" <<'WRAPPER'
#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")" && pwd)
checkout="$root/Polygames"
export JAVA_HOME="$HOME/.cache/hgnn-boardgame/paper-suite-v1/native/lib/jvm"
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$JAVA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$JAVA_HOME/lib/server:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$checkout:$checkout/build/src:$checkout/build/src/tube:$checkout/build/src/mcts:$checkout/src/tube${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
exec "$root/cuda-venv/bin/python" "$@"
WRAPPER
chmod +x "$Root/hgnn-polygames"
"$Root/hgnn-polygames" -c 'import torch, tube; from pypolygames.env_creation_helpers import create_game; assert torch.cuda.device_count() >= 8'
printf '\n[READY] %s\n' "$Root"
)
```

Khi thấy `[READY]`, vào **PowerShell 7** ở repo và dán khối đã đặt biến tại đầu mục 8. Chạy dòng dưới để gọi riêng original với đúng budget. Kết quả ở `experiment/experiment.json` ghi source, scratch, zero-shot, fine-tune và đối chứng.

```powershell
$Poly = "$LinuxHome/.cache/hgnn-boardgame/polygames-paper"
wsl.exe -d $Distro --cd $LinuxRepo --exec "$Poly/hgnn-polygames" -B "$LinuxRepo/$Paper/Polygames/run_original.py" run --preset paper --stage all --game Hex --source-size 7 --target-size 9 --seed $Seed --device cuda:0 --checkout "$Poly/Polygames" --java $Native.java --javac $Native.javac --win-score
```

### 8.5 Các phần cần môi trường tác giả hoặc còn thiếu cầu nối

**GraphAra/HexAra original.** Rainbow ở lô chính đã có runtime WSL. GraphAra cần checkout tác giả có binary HexAra, checkpoint TorchScript và cấu hình thiết bị. Dockerfile phát hành tham chiếu đường dẫn riêng của tác giả, cho nên repo này chưa có bộ cài GraphAra độc lập. Nếu đã có môi trường Linux tương thích, dùng khối dưới trong PowerShell 7. Chạy generator và trainer theo cấu hình tác giả ở hai cửa sổ có cùng checkout. [Hướng dẫn HexAra của tác giả](https://github.com/yannikkellerde/GNN_Hex/tree/f24a9511963aa5a8599c33c089916a01494df158#running-hexara)

```powershell
$GraphAra = Read-Host 'Nhap duong dan Linux toi checkout GraphAra da build'
$GraphPython = Read-Host 'Nhap duong dan Linux toi Python cua GraphAra'
$Stage = Read-Host 'Nhap graphara-generator hoac graphara-trainer'
if ($Stage -notin 'graphara-generator', 'graphara-trainer') { throw 'Stage GraphAra khong hop le.' }
wsl.exe -d $Distro --exec $Native.python -B "$LinuxRepo/$Paper/GNN_Hex/run_original.py" run --preset paper --stage $Stage --game Hex --seed $Seed --checkout $GraphAra --python $GraphPython
```

**GRUSM-ESP original.** Cần bộ ALE/FIFO và Condor lịch sử, Python 2, cấu hình `.ini`, mẫu nhận diện và ROM Atari có quyền dùng. Mã tác giả tham chiếu tài nguyên dành riêng cho thí nghiệm. Khi đã có checkout chạy được, dùng lệnh dưới với đúng game và cấu hình. Preset kiểm tra 200 thế hệ, quần thể 100, 5 lượt mỗi ứng viên và sticky action 0,25. [Mã nghiên cứu GRUSM-ESP](https://github.com/Greuseome/reuse/tree/785b15b4a484e1e3ad64f433657ee43b5f1f2e54)

```powershell
$Atari = Read-Host 'Nhap duong dan Linux toi checkout Atari da chuan bi'
$AtariPython = Read-Host 'Nhap duong dan Linux toi Python 2 cua Atari'
$AtariConfig = Read-Host 'Nhap duong dan Linux toi file .ini cua game'
$Game = Read-Host 'Nhap ten game, vi du Pong'
wsl.exe -d $Distro --exec $Native.python -B "$LinuxRepo/$Paper/GRUSM_ESP/run_original.py" run --preset paper --stage all --game $Game --seed $Seed --checkout $Atari --python $AtariPython --config $AtariConfig
```

**Go Adversary train.** Lô có matchup đủ ngân sách của cấu hình cyclic đã phát hành. `victimplay` và `fit` ở `paper` hiện bị chặn trong wrapper, vì tạo dữ liệu và fit đầy đủ đòi hỏi curriculum phân tán của tác giả. [Pipeline tác giả Go Attack](https://github.com/AlignmentResearch/go_attack/tree/a12008625445fb7a123d0d02cebbd11d6d416fd8)

**Dragonchess project và đối đầu Xiangqi.** Dragonchess original dùng trọng tài tác giả. Bản project thiếu trọng tài ba tầng. Xiangqi cần một policy đã huấn luyện có đầu ra nước đi tương thích với luật Xiangqi để so với Pikafish. Hiện 18 runner trong hướng dẫn chưa có policy như vậy.

## 9. Xử lý lỗi thường gặp

| Bạn thấy | Làm tiếp |
| --- | --- |
| `git`, `py` hoặc `pwsh` không được nhận | Đóng cửa sổ, mở lại PowerShell 7 từ Start, rồi kiểm tra phiên bản ở bước 2. |
| Ubuntu hiện WSL 1 hoặc không khởi động | Đọc `wsl --list --verbose`. Thực hiện lại bước 2 với đúng tên distro. Nếu máy báo thiếu ảo hóa, mở Task Manager → Performance → CPU để kiểm tra `Virtualization`. [Sửa lỗi WSL](https://learn.microsoft.com/windows/wsl/troubleshooting) |
| `Fixed opponent files are missing` hoặc `WSL Ludii bridge missing` | Chạy lại lệnh cài ở bước 3 có `-WinScore`. |
| `FileNotFoundError: .../MiniHexchess/variants.ini` khi fit Ludii Hyper-Agents project | Cập nhật repo và chạy lại phần fit trước khi đánh giá. Xem lệnh bên dưới. |
| Tải một file bị gián đoạn | Chạy lại đúng lệnh vừa dùng sau khi có mạng. Nếu báo sai SHA-256, đối chiếu đúng tên file lỗi trong log và đổi tên riêng file đó trước khi tải lại. |
| `FAIL` hoặc điểm trống | Mở `run.json`, `error.log` hoặc `win_score.json` ở đường dẫn trong `Detail`. `truncated`, `errors` và `illegal_moves` cho biết ván nào không có kết quả hợp lệ. |
| Lô bị mất điện hoặc đóng cửa sổ | Giữ thư mục `outputs`. Chạy lại baseline bị gián đoạn theo bước 4 để có thư mục mới, rồi chạy lệnh tổng hợp ở bước 5. |
| `nauc_common.csv` trống | Xem `nauc_actions.csv` và cột `win_score_status` trong `runs.csv`. Cần hai series hoàn tất có đoạn nước giao nhau và cùng cấu hình chấm. |

**Chạy lại Ludii Hyper-Agents project trên Linux.** Bước fit đọc luật MiniHexchess để trích đặc trưng từ các game huấn luyện trong kho round-robin. Ba lượt giữ riêng Qubic, GameOfY và Hex có thể cùng lỗi nếu bản clone thiếu file luật. Khi fit lỗi, bước đánh giá sẽ bị bỏ qua vì chưa có mô hình đã fit.

Tại thư mục gốc của repo, dùng môi trường Python của lần chạy trước. Các lệnh sau cập nhật mã và chạy lại ba lượt, mỗi lượt fit rồi đánh giá trên game được giữ riêng.

```bash
git pull --ff-only origin main &&
git ls-files --error-unmatch MiniHexchess/variants.ini &&
(
for game in 'Qubic:ludii56' GameOfY Hex; do
  python -B Baseline_Model/Paper_Architectures/Ludii_Hyper_Agents/run_project.py \
    run --preset paper --stage all --game "$game" --win-score || exit "$?"
done
)
```

Khi chia sẻ kết quả, gửi mã commit, thư mục report, và `run.json` cùng log cần đối chiếu. Người nhận có thể đọc seed, luật bàn, ngân sách và đối thủ của chính lượt đó.
