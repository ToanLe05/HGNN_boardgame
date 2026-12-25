# Chạy đủ 8 baseline trên Windows

Hướng dẫn này dành cho máy Windows 10 hoặc 11 64-bit (Intel/AMD) mới. Bạn sẽ tải dự án, cài các công cụ cần thiết, chạy đủ thí nghiệm qua các file `run_study.py` và xuất biểu đồ. Dùng một cửa sổ **PowerShell** thông thường. Sao chép **từng khối lệnh**, dán vào cửa sổ đó, bấm Enter và đợi xong rồi chuyển sang khối tiếp theo.

Study dùng kiến trúc của các baseline trong pipeline SAC và transfer của dự án. Các mốc thí nghiệm đến từ cấu hình trong repo. Study chạy CPU mặc định trên Windows. Bạn cần Internet để cài đặt, ổ đĩa còn chỗ trống cho checkpoint và báo cáo, và nguồn điện ổn định cho các lượt dài.

## 1. Cài Git, Python, Java và Visual C++ Runtime

Mở menu Start, tìm **PowerShell** và mở. Dán khối này. Nếu Windows hiện hộp thoại cài đặt, làm theo thông báo trên màn hình.

```powershell
winget install --id Git.Git --exact --source winget --accept-source-agreements --accept-package-agreements
if ($LASTEXITCODE -ne 0) { throw 'Khong cai duoc Git.' }
winget install --id Python.Python.3.12 --exact --source winget --accept-source-agreements --accept-package-agreements
if ($LASTEXITCODE -ne 0) { throw 'Khong cai duoc Python 3.12.' }
winget install --id Microsoft.OpenJDK.21 --exact --source winget --accept-source-agreements --accept-package-agreements
if ($LASTEXITCODE -ne 0) { throw 'Khong cai duoc Java 21.' }
winget install --id 'Microsoft.VCRedist.2015+.x64' --exact --source winget --accept-source-agreements --accept-package-agreements
if ($LASTEXITCODE -ne 0 -and $LASTEXITCODE -ne 0x8A15002B) { throw 'Khong cai duoc Visual C++ Runtime x64.' }
```

Nếu báo không tìm thấy `winget`, cài hoặc cập nhật **App Installer** trong Microsoft Store. Bạn cũng có thể dùng trình cài đặt chính thức cho các mục bị lỗi. Chọn Git for Windows x64, Python **Windows installer (64-bit)** 3.12, có **Python Launcher**, Microsoft OpenJDK **21 x64** và Visual C++ Redistributable **x64** để nạp các thư viện Windows của PyTorch. [WinGet](https://learn.microsoft.com/en-us/windows/package-manager/winget/) · [Git](https://git-scm.com/install/windows) · [Python 3.12](https://www.python.org/downloads/release/python-31210/) · [Java 21](https://learn.microsoft.com/en-us/java/openjdk/install) · [Visual C++ Runtime](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist)

**Đóng PowerShell và mở lại** để nhận đường dẫn của các công cụ vừa cài.

## 2. Tải dự án và tạo môi trường Python

Khối này tạo thư mục `HGNN-Study` trong thư mục người dùng. Nếu đã chạy bước này, lần sau khối lệnh sẽ vào lại cùng thư mục.

```powershell
$ErrorActionPreference = 'Stop'
$Repo = Join-Path $env:USERPROFILE 'HGNN-Study'
git --version
if ($LASTEXITCODE -ne 0) { throw 'Hay kiem tra Git o buoc 1.' }
py -3.12 --version
if ($LASTEXITCODE -ne 0) { throw 'Hay kiem tra Python Launcher o buoc 1.' }

if (-not (Test-Path -LiteralPath (Join-Path $Repo '.git'))) {
    git clone --depth 1 --branch main https://github.com/ToanLe05/HGNN_boardgame.git $Repo
    if ($LASTEXITCODE -ne 0) { throw 'Tai du an that bai.' }
}
Set-Location -LiteralPath $Repo
if (-not (Test-Path -LiteralPath '.\Baseline_Model\Paper_Architectures\AlphaViT\run_study.py')) {
    throw 'Ban clone chua co pipeline study. Kiem tra lai repo va nhanh main.'
}
if (-not (Test-Path -LiteralPath '.\.venv\Scripts\python.exe')) {
    py -3.12 -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Tao .venv that bai.' }
}
$Py = (Resolve-Path -LiteralPath '.\.venv\Scripts\python.exe').Path
& $Py -m pip install --prefer-binary -r '.\repro\paper_suite\windows-requirements.txt' 'py7zr==1.0.0'
if ($LASTEXITCODE -ne 0) { throw 'Cai thu vien that bai. Kiem tra Python 3.12 x64 va Internet.' }
& $Py -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Thu vien Python dang xung dot.' }
& $Py -B -c "import sys, torch; print(sys.executable); print('PyTorch', torch.__version__)"
if ($LASTEXITCODE -ne 0) { throw 'PyTorch chua san sang.' }
```

Dòng cuối sẽ hiện đường dẫn có `HGNN-Study\.venv` và bản PyTorch CPU. Các bước sau gọi trực tiếp Python trong `.venv`. [Bản PyTorch và kho wheel](https://pytorch.org/get-started/previous-versions/) · [py7zr](https://pypi.org/project/py7zr/1.0.0/)

## 3. Chuẩn bị Java và hai engine cố định

Khối lệnh đặt Java 21 cho cửa sổ hiện tại, tải đúng bản **Ludii 1.3.14** và **Pikafish 2026-09-06**, kiểm tra SHA-256 theo manifest trong repo và giải nén engine Windows cùng mạng `pikafish.nnue`. Giữ cả hai tệp Pikafish trong cùng thư mục. [Manifest của dự án](Baseline_Model/FixedOpponents/assets.json) · [Ludii](https://ludii.games/download.php) · [Pikafish 2026-09-06](https://github.com/official-pikafish/Pikafish/releases/tag/Pikafish-2026-09-06)

```powershell
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Join-Path $env:USERPROFILE 'HGNN-Study')
$Py = (Resolve-Path -LiteralPath '.\.venv\Scripts\python.exe').Path

$MicrosoftJava = Get-ChildItem -Path (Join-Path $env:ProgramFiles 'Microsoft\jdk-21*') -Directory -ErrorAction SilentlyContinue |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
if ($MicrosoftJava) {
    $env:JAVA_HOME = $MicrosoftJava.FullName
} elseif (Get-Command javac.exe -ErrorAction SilentlyContinue) {
    $env:JAVA_HOME = Split-Path -Parent (Split-Path -Parent (Get-Command javac.exe).Source)
}
if (-not $env:JAVA_HOME -or -not (Test-Path -LiteralPath (Join-Path $env:JAVA_HOME 'bin\server\jvm.dll'))) {
    throw 'Khong tim thay JVM x64. Kiem tra lai Java 21 o buoc 1.'
}
& (Join-Path $env:JAVA_HOME 'bin\javac.exe') -version
if ($LASTEXITCODE -ne 0) { throw 'Java chua san sang.' }

$Fixed = (Resolve-Path -LiteralPath '.\Baseline_Model\FixedOpponents').Path
$Assets = Get-Content -Raw -Encoding UTF8 (Join-Path $Fixed 'assets.json') | ConvertFrom-Json
function Get-StudyAsset([string]$RelativePath) {
    $Entry = $Assets | Where-Object { $_.path -eq $RelativePath } | Select-Object -First 1
    if (-not $Entry.sha256 -or -not $Entry.url) { throw "Thieu thong tin tai cho $RelativePath" }

    $Destination = Join-Path $Fixed $RelativePath
    if ((Test-Path -LiteralPath $Destination) -and (Get-FileHash -LiteralPath $Destination -Algorithm SHA256).Hash -eq $Entry.sha256) {
        return $Destination
    }
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Destination) | Out-Null
    $Partial = "$Destination.part"
    Write-Host "[DOWNLOAD] $RelativePath"
    Invoke-WebRequest -UseBasicParsing -Uri $Entry.url -OutFile $Partial
    if ((Get-FileHash -LiteralPath $Partial -Algorithm SHA256).Hash -ne $Entry.sha256) {
        throw "SHA-256 khong khop cho $RelativePath. Chay lai buoc 3 de tai lai."
    }
    Move-Item -LiteralPath $Partial -Destination $Destination -Force
    return $Destination
}

$Jar = Get-StudyAsset '_shared/Ludii-1.3.14/downloads/Ludii-1.3.14.jar'
$JarFolder = Join-Path $Fixed '_shared/Ludii-1.3.14/upstream'
New-Item -ItemType Directory -Force -Path $JarFolder | Out-Null
Copy-Item -LiteralPath $Jar -Destination (Join-Path $JarFolder 'Ludii-1.3.14.jar') -Force
$Archive = Get-StudyAsset 'Xiangqi/Pikafish-2026-09-06/downloads/Pikafish.2026-09-06.7z'

@'
import hashlib
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import py7zr

root, archive = map(Path, sys.argv[1:])
rel = "Xiangqi/Pikafish-2026-09-06/upstream"
expected = {item["path"]: item["sha256"] for item in json.loads((root / "assets.json").read_text(encoding="utf-8-sig"))}
files = ["Pikafish-Windows-x86-64-universal.exe", "pikafish.nnue"]
destination = root / rel
destination.mkdir(parents=True, exist_ok=True)
with TemporaryDirectory(dir=archive.parent) as unpacked:
    with py7zr.SevenZipFile(archive) as source:
        if not set(files).issubset(source.getnames()):
            raise SystemExit("Pikafish archive has unexpected members")
        source.extract(path=unpacked, targets=files)
    nnue = Path(unpacked) / "pikafish.nnue"
    with nnue.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected[f"{rel}/{nnue.name}"]:
            raise SystemExit("Pikafish NNUE SHA-256 mismatch")
    for name in files:
        shutil.copy2(Path(unpacked) / name, destination / name)
print("[READY] Ludii 1.3.14 and Pikafish 2026-09-06")
'@ | & $Py -B -X utf8 - $Fixed $Archive
if ($LASTEXITCODE -ne 0) { throw 'Khong chuan bi duoc Pikafish.' }
```

Nếu mở lại PowerShell trước khi chạy study, dán lại khối bước 3 để đặt lại `JAVA_HOME`. Các bản tải hợp lệ được dùng lại. Khi Java trên PATH là bản khác, cài Microsoft OpenJDK 21 để khối lệnh tìm được bản 21 trong `Program Files\Microsoft`.

## 4. Kiểm tra trước khi train

Khối đầu gọi đối thủ cố định của mỗi game theo đúng đường dẫn và luật của study. Nó kiểm tra engine có trả về một nước hợp lệ trên mỗi bàn và bộ dữ liệu dùng để fit **Ludii Hyper-Agents** có hai game ngoài tập thí nghiệm là Agon và Toono. Nó không huấn luyện mô hình.

```powershell
$ErrorActionPreference = 'Stop'
Set-Location -Path (Join-Path $env:USERPROFILE 'HGNN-Study')
$Py = (Resolve-Path -LiteralPath '.\.venv\Scripts\python.exe').Path
$env:MPLBACKEND = 'Agg'

@'
import sys

import jpype
from Baseline_Model.FixedOpponents import arena
from Baseline_Model.Paper_Architectures.study.adapters import StudyAdapter
from Baseline_Model.Paper_Architectures.study.evaluation import Evaluator
from Baseline_Model.Paper_Architectures.study.protocol import study_config
from Baseline_Model.Paper_Architectures.study.runner import forest_priors
from Experiments.selfplay_esp import BASELINES

print("JVM:", jpype.getDefaultJVMPath())
cfg = study_config("Ludii_Hyper_Agents")
_, evidence = forest_priors("Ludii_Hyper_Agents", cfg, list(cfg["routes"]))
print("[OK] Hyper-Agents, fit tracks:", ", ".join(evidence["fit_tracks"]))
sys.path.insert(0, str(BASELINES))
for level, route in cfg["routes"].items():
    domain = cfg["domains"][route["target"]]
    game = StudyAdapter(domain["game"], domain["board"], cfg["encoding_cache_size"])
    evaluator = Evaluator(route, domain, game, cfg["seeds"][0], cfg["evaluation"])
    spec = evaluator.opponents[0]
    board = game.board()
    legal = game.legal_names(board)
    engine = arena.build_opponent(game.game, spec, evaluator.profile, cfg["seeds"][0])
    try:
        engine.start(1)
        move = engine.select(board, [], legal)
        if move not in legal:
            raise SystemExit(f"{level}: illegal first move {move!r}")
        print(f"[OK] {level} / {spec['id']} / {move}")
    finally:
        engine.close()
'@ | & $Py -B -X utf8 -
if ($LASTEXITCODE -ne 0) { throw 'Kiem tra engine that bai. Xem loi ben tren truoc khi train.' }
```

Khối kế tiếp chỉ đọc cấu hình. Nó phải in `[PLAN OK]` đủ 8 lần. Mỗi plan có 3 game đích, 3 seed, 3 nhánh và **495 checkpoint đánh giá**. Mỗi checkpoint lên lịch **100 ván cho từng đối thủ**, ghép 50 cặp khai cuộc rồi đổi bên. Tổng cộng **148.500 ván đánh giá một baseline**, **1.188.000 ván cho 8 baseline**, cộng thêm huấn luyện nguồn, đích và Swiss của Dragonchess. Trên CPU, một lượt có thể kéo dài nhiều ngày. Hãy xem thông báo của chương trình và dung lượng ổ trong lúc chạy.

| Level | Game đích | Đối thủ |
| --- | --- | --- |
| `level1` | Hex 7×7, có swap | Random, UCT 64 rollout, Ludii MC-GRAVE |
| `level2` | Game of Y cạnh 7, không swap | Random, UCT 64 rollout, Ludii MC-GRAVE |
| `level3` | Xiangqi | Random, UCT 64 rollout, Pikafish 2026-09-06 với 2.048 node |

Seed là **36, 13, 11**. Nhánh `same-family` và `cross-family` chuyển từ checkpoint nguồn của chính lượt đó. Nhánh `scratch` bắt đầu từ đầu. Đánh giá đích ở **0, 5, 12, 25, 50 episode**. Mốc nguồn đi đến **2.500 episode** cho SAC hoặc **50 thế hệ CMA-ES** cho Dragonchess. Mỗi nhánh transfer dùng đủ 5 mốc nguồn. [Cấu hình study](Baseline_Model/Paper_Architectures/study/protocol.py)

```powershell
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Join-Path $env:USERPROFILE 'HGNN-Study')
$Py = (Resolve-Path -LiteralPath '.\.venv\Scripts\python.exe').Path
$Models = @(
    'AlphaViT', 'Dragonchess_CMAES', 'GNN_Hex', 'Go_Adversary',
    'KLENT', 'Ludii_Hyper_Agents', 'Polygames', 'Searchless_Chess'
)
foreach ($Model in $Models) {
    $Runner = ".\Baseline_Model\Paper_Architectures\$Model\run_study.py"
    $RawPlan = & $Py -B -X utf8 $Runner plan
    if ($LASTEXITCODE -ne 0) { throw "Plan that bai: $Model" }
    $Plan = ($RawPlan -join [Environment]::NewLine) | ConvertFrom-Json
    if ($Plan.smoke -ne $false -or $Plan.scheduled_target_checkpoints -ne 495 -or
        $Plan.settings.evaluation.games_per_opponent -ne 100) {
        throw "Ngan sach study khong dung: $Model"
    }
    Write-Host "[PLAN OK] $Model - 495 checkpoints x 3 opponents x 100 games"
}
```

## 5. Chạy đủ thí nghiệm

Dán cả khối. Giữ máy cắm nguồn và tránh để máy Sleep trong lúc chạy. Script chạy tuần tự và báo trạng thái từng baseline. Lệnh train giữ nguyên cấu hình đầy đủ của study.

```powershell
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Join-Path $env:USERPROFILE 'HGNN-Study')
$Py = (Resolve-Path -LiteralPath '.\.venv\Scripts\python.exe').Path
$env:MPLBACKEND = 'Agg'
$Models = @(
    'AlphaViT', 'Dragonchess_CMAES', 'GNN_Hex', 'Go_Adversary',
    'KLENT', 'Ludii_Hyper_Agents', 'Polygames', 'Searchless_Chess'
)
$RetryIncomplete = @()

$Study = '.\results\paper_baseline_study'
$RunMap = Join-Path $Study 'windows-full-run-ids.json'
New-Item -ItemType Directory -Force -Path $Study | Out-Null
$RunIds = [ordered]@{}
if (Test-Path -LiteralPath $RunMap) {
    (Get-Content -Raw -Encoding UTF8 -LiteralPath $RunMap | ConvertFrom-Json).PSObject.Properties |
        ForEach-Object { $RunIds[$_.Name] = $_.Value }
}

foreach ($Model in $Models) {
    $Previous = $RunIds[$Model]
    if ($Previous) {
        $OldSummary = Join-Path $Study "$Model\$Previous\summary.json"
        if (Test-Path -LiteralPath $OldSummary) {
            $OldStatus = (Get-Content -Raw -Encoding UTF8 -LiteralPath $OldSummary | ConvertFrom-Json).status
            if ($OldStatus -eq 'completed' -or ($OldStatus -eq 'incomplete' -and $Model -notin $RetryIncomplete)) {
                Write-Host "[SKIP/$OldStatus] $Model $Previous"
                continue
            }
        }
        Write-Host "[RETRY] $Model - giu lai thu muc $Previous"
    }
    $RunId = 'windows-full-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '-' + [Guid]::NewGuid().ToString('N').Substring(0, 8)
    $RunIds[$Model] = $RunId
    $RunIds | ConvertTo-Json | Set-Content -LiteralPath $RunMap -Encoding UTF8

    Write-Host "[RUN] $Model $RunId"
    $Runner = ".\Baseline_Model\Paper_Architectures\$Model\run_study.py"
    & $Py -B -u -X utf8 $Runner run --run-id $RunId
    $ExitCode = $LASTEXITCODE
    $SummaryPath = Join-Path $Study "$Model\$RunId\summary.json"
    $Status = if (Test-Path -LiteralPath $SummaryPath) {
        (Get-Content -Raw -Encoding UTF8 -LiteralPath $SummaryPath | ConvertFrom-Json).status
    } else { 'missing-summary' }

    if ($ExitCode -eq 0 -and $Status -eq 'completed') {
        Write-Host "[OK] $Model $RunId"
    } elseif ($Status -eq 'incomplete') {
        Write-Warning "[INCOMPLETE] $Model $RunId - $SummaryPath"
    } else {
        Write-Warning "[FAIL] $Model $RunId - exit=$ExitCode status=$Status - $SummaryPath"
    }
}

Write-Host "Run IDs: $RunMap"
```

- `[OK]` nghĩa là toàn bộ lịch đánh giá của baseline đã có kết quả hợp lệ.
- `[INCOMPLETE]` nghĩa là lịch train và đánh giá đã chạy qua nhưng có ván thiếu kết quả hợp lệ. Mở các file `target_*.json` để xem trường `status`, `error` hoặc giới hạn số nước của ván. Nếu cần thử lại sau khi xử lý nguyên nhân, đổi dòng `$RetryIncomplete = @()` thành danh sách model muốn chạy lại.
- Nếu bị mất điện, đóng cửa sổ hoặc gặp `[FAIL]`, xử lý lỗi rồi dán lại khối. Các baseline đã hoàn tất sẽ được bỏ qua. Lượt bị ngắt bắt đầu lại baseline đó với ID mới, lưu lại các file cũ. Chỉ chạy một cửa sổ study trong cùng repo.

## 6. Tìm kết quả và tạo biểu đồ

Mở File Explorer rồi dán `%USERPROFILE%\HGNN-Study` vào thanh địa chỉ. Hai thư mục chính nằm trong đó.

| Đường dẫn bên trong dự án | Bạn sẽ thấy |
| --- | --- |
| `outputs/paper_baseline_study/<model>/<run-id>/` | Checkpoint `.pt` ở các mốc nguồn và đích. |
| `results/paper_baseline_study/<model>/<run-id>/` | `protocol.json`, `summary.json`, lịch đánh giá của từng seed, `curve.json` và các `target_*.json` có kết quả từng ván. `protocol.json` lưu cấu hình thực tế và dấu vân tay của mã. Repo công khai lấy cấu hình từ runner nên SHA-256 của workbook được để trống khi thiếu bản nội bộ. |
| `results/paper_baseline_study/windows-full-run-ids.json` | ID được khối bước 5 chọn cho từng baseline. |

**Win score** là `(số ván thắng + 0,5 × số ván hòa) / số ván theo lịch` khi đủ kết quả. Các ô score thiếu được để trống. Trục X là **tổng số nước đã áp dụng lên engine của game đích trong self-play**, tính cả hai bên sau khai cuộc. `environment_steps` tăng theo nước thật dù các mốc train được đặt theo episode. Nước đánh giá, tra cứu của UCT và chi phí train nguồn được ghi riêng. Trục này trả lời câu hỏi mô hình cần bao nhiêu tương tác trên game đích để đạt kết quả.

Khối dưới xuất dữ liệu quan sát ở **tất cả mốc nguồn** đã có `curve.json`. Biểu đồ so sánh cùng game, cùng nhánh, cùng đối thủ. Với transfer, nó dùng checkpoint nguồn cuối theo lịch của mỗi phương pháp. Với scratch, mốc nguồn là 0. Để vào biểu đồ, một mô hình phải có đủ 3 seed và điểm cho cả 5 checkpoint đích của nhóm đó. Trong từng nhóm, **K chung** là mốc số nước cuối nhỏ nhất trong các đường đủ điều kiện. Với mọi ngân sách `K` đến mốc đó, `nAUC(K)` bằng diện tích dưới đường win score từ 0 đến K chia cho K. Nội suy thẳng giữa hai điểm đã đo. Biểu đồ lấy trung bình 3 seed và ghi số mô hình thực sự có mặt.

```powershell
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Join-Path $env:USERPROFILE 'HGNN-Study')
$Py = (Resolve-Path -LiteralPath '.\.venv\Scripts\python.exe').Path
$env:MPLBACKEND = 'Agg'

@'
import csv
import json
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
import numpy as np
from Baseline_Model.Paper_Architectures.reproduction_scores import normalized_auc

study = Path("results/paper_baseline_study")
models = (
    "AlphaViT", "Dragonchess_CMAES", "GNN_Hex", "Go_Adversary",
    "KLENT", "Ludii_Hyper_Agents", "Polygames", "Searchless_Chess",
)
targets = {"level1": "Hex7x7", "level2": "GameOfY7", "level3": "Xiangqi"}
arms = ("same-family", "cross-family", "scratch")
fixed = {"level1": "Ludii MC-GRAVE", "level2": "Ludii MC-GRAVE", "level3": "Pikafish 2026-09-06"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def dump_csv(name, columns, rows):
    with (report / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns.split())
        writer.writeheader()
        writer.writerows(rows)


map_file = study / "windows-full-run-ids.json"
if not map_file.is_file():
    raise SystemExit("Run step 5 first.")
run_ids = read_json(map_file)
report = study / "reports" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
report.mkdir(parents=True)
points_csv, coverage_csv, area_csv = [], [], []
series = defaultdict(dict)
source_milestones = {}

for model in models:
    run_id = run_ids.get(model)
    if not run_id:
        continue
    run = study / model / run_id
    protocol_file = run / "protocol.json"
    if not protocol_file.is_file():
        continue
    protocol = read_json(protocol_file)
    if (protocol.get("smoke") is not False or protocol.get("scheduled_target_checkpoints") != 495
            or protocol["settings"]["evaluation"]["games_per_opponent"] != 100
            or set(protocol["seed_values"]) != {36, 13, 11}):
        raise SystemExit(f"Unexpected full protocol in {protocol_file}")
    planned = protocol["settings"]["target_progress"]
    source_milestones[model] = max(protocol["source_milestones_used_for_adaptation"])
    for path in sorted(run.glob("level*/seed_*/*/train_*/curve.json")):
        level = path.relative_to(run).parts[0]
        curve = read_json(path)
        checkpoints = curve["checkpoints"]
        common = dict(model=model, run_id=run_id, level=level, target=curve["target"],
                      arm=curve["arm"], seed=curve["seed"], TRAINprog=curve["TRAINprog"])
        axis = [p["training"]["environment_steps"] for p in checkpoints]
        for opponent in ("Random", "UCT", fixed[level]):
            values = []
            for step, point in zip(axis, checkpoints, strict=True):
                match = point["opponents"][opponent]
                values.append(match["score"])
                points_csv.append(dict(
                    **common, opponent=opponent, TESTprog=point["progress"], environment_steps=step,
                    score=match["score"], completed_score=match["completed_score"],
                    wins=match["wins"], draws=match["draws"], losses=match["losses"],
                    scheduled=match["scheduled"], completed=match["completed"],
                    errors=match["errors"], illegal_moves=match["illegal_moves"], truncated=match["truncated"],
                    evaluation_steps=match["evaluation_steps"], evaluation_candidate_moves=match["evaluation_candidate_moves"],
                    uct_search_steps=match["uct_search_steps"],
                    source_environment_steps=curve.get("source_cost", {}).get("environment_steps"),
                    source_fitness_steps=curve.get("source_cost", {}).get("fitness_steps"),
                ))
            selected = 0 if curve["arm"] == "scratch" else source_milestones[model]
            if (curve["TRAINprog"] == selected and [p["progress"] for p in checkpoints] == planned
                    and axis[0] == 0 and normalized_auc(axis, values) is not None):
                key = level, curve["arm"], opponent, model
                series[key][curve["seed"]] = (axis, values)

for level, target in targets.items():
    for arm in arms:
        for opponent in ("Random", "UCT", fixed[level]):
            cohort = {}
            for model in models:
                seeds = series.get((level, arm, opponent, model), {})
                included = set(seeds) == {36, 13, 11}
                if included:
                    cohort[model] = seeds
                coverage_csv.append(dict(
                    level=level, target=target, arm=arm, opponent=opponent, model=model,
                    run_id=run_ids.get(model, ""), valid_seeds=len(seeds), included=included,
                ))
            if not cohort:
                continue
            end = min(x[-1] for seeds in cohort.values() for x, _ in seeds.values())
            grid = sorted({end, 0, *(k for seeds in cohort.values() for x, _ in seeds.values() for k in x if k < end)})
            fig, (score_plot, area_plot) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
            for model, seeds in cohort.items():
                score = np.mean([np.interp(grid, x, y) for x, y in seeds.values()], axis=0)
                area = [mean(normalized_auc(x, y, stop=k, start=0) for x, y in seeds.values()) for k in grid[1:]]
                score_plot.plot(grid, score, label=model)
                area_plot.plot(grid[1:], area, label=model)
                area_csv.append(dict(
                    level=level, target=target, arm=arm, opponent=opponent, model=model,
                    run_id=run_ids[model], source_milestone=0 if arm == "scratch" else source_milestones[model],
                    common_environment_steps=end, mean_nauc=area[-1], mean_win_score_at_common_end=score[-1],
                    compared_models=len(cohort), seeds=len(seeds),
                ))
            fig.suptitle(f"{target} / {arm} / {opponent} ({len(cohort)}/{len(models)} models)")
            for ax, label in ((score_plot, "Win score"), (area_plot, "nAUC from 0 to K")):
                ax.set_ylabel(label)
                ax.set_ylim(-0.02, 1.02)
                ax.grid(alpha=0.25)
            score_plot.legend(fontsize=8, ncol=2)
            area_plot.set_xlabel("K / cumulative target-training game-engine moves")
            name = re.sub(r"[^a-zA-Z0-9_-]+", "_", f"{level}_{arm}_{opponent}")
            fig.savefig(report / f"{name}.png", dpi=150, bbox_inches="tight")
            plt.close(fig)

dump_csv("win_score_by_moves.csv",
         "model run_id level target arm seed TRAINprog opponent TESTprog environment_steps score completed_score "
         "wins draws losses scheduled completed errors illegal_moves truncated evaluation_steps evaluation_candidate_moves "
         "uct_search_steps source_environment_steps source_fitness_steps", points_csv)
dump_csv("nauc_common.csv",
         "level target arm opponent model run_id source_milestone common_environment_steps mean_nauc "
         "mean_win_score_at_common_end compared_models seeds", area_csv)
dump_csv("coverage.csv", "level target arm opponent model run_id valid_seeds included", coverage_csv)
print(f"[REPORT] {report.resolve()}")
print(f"Observed scores: {len(points_csv)} rows. Comparable nAUC: {len(area_csv)} rows.")
if not area_csv:
    print("No complete three-seed series yet. Check coverage.csv and the selected run summaries.")
'@ | & $Py -B -X utf8 -
if ($LASTEXITCODE -ne 0) { throw 'Tao bao cao that bai. Xem loi ben tren.' }
```

Dòng `[REPORT]` chỉ thư mục mới chứa các file sau.

- `win_score_by_moves.csv` để mở bằng Excel hoặc phân tích tiếp. Mỗi dòng là một checkpoint của một seed gặp một đối thủ. Bảng này giữ cả `completed_score` và số ván lỗi để chẩn đoán.
- `nauc_common.csv` gồm nAUC và win score trung bình tại cùng ngân sách nước đi trong từng nhóm.
- `coverage.csv` cho biết baseline và đối thủ nào đã đủ seed. Khi chưa có đường đủ dữ liệu, báo cáo vẫn có bảng quan sát và bảng độ phủ.
- `*.png` có hai ô. Ô trên là win score theo số nước đi. Ô dưới là nAUC tích lũy theo ngân sách nước đi K. Mỗi hình ghi rõ game, nhánh và đối thủ.

## Khi chạy gặp lỗi

| Hiện tượng | Làm gì |
| --- | --- |
| Không tìm thấy `git`, `py` hoặc Java | Hoàn tất bước 1 rồi đóng và mở lại PowerShell. Java của study được kiểm tra ở bước 3 và bước 4. |
| `DLL load failed` khi import PyTorch | Cài Visual C++ Redistributable x64 ở bước 1 rồi mở lại PowerShell. |
| `No matching distribution found` lúc cài pip | Kiểm tra đang dùng Python 3.12 **x64**, truy cập được PyPI, kho PyTorch và kho PyG. Giữ phiên bản lib trong requirements khi tái lập. |
| `FileNotFoundError`, `jvm.dll` hoặc Pikafish không khởi động | Chạy lại bước 3 và bước 4. Kiểm tra cả file `.exe` lẫn `pikafish.nnue` cùng thư mục. |
| `No sufficient SAC actor updates` hoặc nhiều ván `truncated` | Xem `summary.json` và các bản ghi đánh giá đã sinh ra. Nếu phải đổi giới hạn nước hoặc ngân sách, ghi rõ cấu hình mới và dùng cùng quy tắc cho các mô hình trong nhóm so sánh. |
| `No complete three-seed series yet` | Xem `coverage.csv`, cột `valid_seeds` và `summary.json` của từng lượt. Các ván lỗi hoặc bị cắt ở giới hạn nước làm score chính thức trống. Chạy xuất lại sau khi có đủ dữ liệu hợp lệ. |

Ghi lại commit GitHub đã dùng bằng lệnh `git rev-parse HEAD`. Khi chia sẻ kết quả, gửi kèm `protocol.json`, `evaluation_protocol.json`, các file CSV và ảnh. Sau khi chạy xong, giữ cùng lượt `outputs` và `results` để truy xuất lại checkpoint và kết quả.
