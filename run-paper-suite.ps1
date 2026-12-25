[CmdletBinding()]
param(
    [ValidateRange(0, 2147483647)][int]$Seed = 1729,
    [ValidateSet('Searchless_Chess', 'Ludii_Hyper_Agents', 'Dragonchess_CMAES', 'Polygames', 'AlphaViT', 'GNN_Hex', 'Go_Adversary', 'KLENT', 'GRUSM_ESP')]
    [string[]]$Models = @(
        'Searchless_Chess', 'Ludii_Hyper_Agents', 'Dragonchess_CMAES',
        'Polygames', 'AlphaViT', 'GNN_Hex', 'Go_Adversary', 'KLENT', 'GRUSM_ESP'
    ),
    [string]$LudiiEvalGame = '',
    [ValidateSet('Qubic:ludii56', 'GameOfY', 'Hex')][string]$LudiiProjectGame,
    [switch]$WinScore,
    [ValidateRange(2, 100000)][int]$ScoreGames,
    [switch]$Check
)

& {
    $ErrorActionPreference = 'Stop'
    $PSNativeCommandUseErrorActionPreference = $false

    $root = $PSScriptRoot
    $paper = 'Baseline_Model/Paper_Architectures'
    if ($ScoreGames -and (-not $WinScore -or ($ScoreGames % 2))) {
        throw '-ScoreGames requires -WinScore and an even number of games.'
    }
    if ($Models.Count -ne @($Models | Select-Object -Unique).Count) {
        throw 'Choose each model once per suite run.'
    }

    $rel = 'outputs/paper_reproduction/paper-' + (Get-Date -Format 'yyyyMMdd-HHmmss-fff')
    $tools = Join-Path $root '.venv/tools'
    $py = Join-Path $root '.venv/Scripts/python.exe'
    $ecj = Join-Path $tools 'paper-cache/ecj.jar'
    $tcc = Join-Path $tools 'tcc/tcc.exe'
    $rows = [System.Collections.Generic.List[object]]::new()

    function Read-Json([string]$Path) {
        Get-Content -LiteralPath $Path -Encoding UTF8 -Raw | ConvertFrom-Json
    }

    foreach ($path in @($py, $ecj, $tcc, (Join-Path $tools 'paper-suite.json'), (Join-Path $tools 'paper-native.json'))) {
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
            throw "Missing $path. Run setup-paper-suite.ps1 from this checkout."
        }
    }
    $windows = Read-Json (Join-Path $tools 'paper-suite.json')
    $native = Read-Json (Join-Path $tools 'paper-native.json')
    $java = $windows.java
    if (-not (Test-Path -LiteralPath $java -PathType Leaf)) {
        throw 'The Windows Java path changed. Run setup-paper-suite.ps1 with -JavaHome.'
    }

    $pathsInWsl = @(& wsl.exe -d $native.wsl_distribution --exec wslpath -a $root)
    if ($LASTEXITCODE -ne 0 -or $pathsInWsl.Count -ne 1) {
        throw "Could not map this checkout into WSL distribution $($native.wsl_distribution)."
    }
    $wslRoot = $pathsInWsl[0].Trim()

    if ($Check) {
        & $java -version
        if ($LASTEXITCODE -ne 0) { throw 'Windows Java check failed.' }
        & $py -B -X utf8 (Join-Path $root 'repro/paper_suite/setup_assets.py') check
        if ($LASTEXITCODE -ne 0) { throw 'Windows dependency or asset check failed.' }
        if ($WinScore -and ($Models -contains 'Searchless_Chess' -or $Models -contains 'Go_Adversary' -or $Models -contains 'KLENT')) {
            & $py -B -X utf8 (Join-Path $root 'repro/paper_suite/setup_assets.py') check-fixed
            if ($LASTEXITCODE -ne 0) { throw 'Fixed opponent files are missing or damaged. Rerun setup-paper-suite.ps1 with -WinScore.' }
        }
        & wsl.exe -d $native.wsl_distribution --exec $native.python -B -c 'import torch, graph_tool.all, torch_geometric, torch_scatter, torch_sparse; print("WSL GraphDQN imports verified")'
        if ($LASTEXITCODE -ne 0) { throw 'WSL GraphDQN check failed.' }
        if ($WinScore -and 'GNN_Hex' -in $Models) {
            & wsl.exe -d $native.wsl_distribution --exec $native.python -B -c 'import jpype; print(jpype.getDefaultJVMPath())'
            if ($LASTEXITCODE -ne 0) { throw 'WSL Ludii bridge missing. Rerun setup-paper-suite.ps1 with your WSL distribution.' }
        }
        & wsl.exe -d $native.wsl_distribution --exec $native.katago version
        if ($LASTEXITCODE -ne 0) { throw 'WSL KataGo check failed.' }

        foreach ($model in $Models) {
            foreach ($mode in @('original', 'project')) {
                $runner = Join-Path $root "$paper/$model/run_$($mode).py"
                $planArgs = @('plan', '--preset', 'paper')
                if ($WinScore) { $planArgs += '--win-score' }
                $plan = @(& $py -B -X utf8 $runner @planArgs)
                if ($LASTEXITCODE -ne 0) { throw "Could not plan $model/$mode." }
                $null = ($plan -join [Environment]::NewLine) | ConvertFrom-Json
            }
        }
        if ('Polygames' -in $Models) {
            $polygamesRuntime = if ($native.polygames_python) { $native.polygames_python } else { $native.python }
            $devices = @(& wsl.exe -d $native.wsl_distribution --exec $polygamesRuntime -B -c 'import torch; print(torch.cuda.device_count())')
            if ($LASTEXITCODE -ne 0 -or $devices.Count -eq 0 -or $devices[-1] -notmatch '^\s*\d+\s*$') {
                throw 'Could not check CUDA devices in the Polygames runtime.'
            }
            if ([int]$devices[-1] -lt 8 -or -not $native.polygames_checkout) {
                Write-Host "[BLOCKED] Polygames/original requires a built checkout and 8 CUDA devices. Visible devices: $($devices[-1])."
            }
        }
        Write-Host "[READY] Windows and WSL prerequisites verified. Plans checked: $($Models.Count * 2)."
        return
    }

    function Report($Name, $Status, $Detail) {
        $rows.Add([pscustomobject]@{ Run = $Name; Status = $Status; Detail = $Detail })
        Write-Host "[$Status] $Name  $Detail"
    }

    function Invoke-Paper(
        [string]$Model, [string]$Mode, [string]$Stage, [string[]]$Options = @(),
        [string]$Runtime = 'windows', [string]$Verb = 'run', [string]$Device = 'cpu',
        [string]$Track
    ) {
        $name = if ($Track) { "$Model/$Mode/$Track/$Verb-$Stage" } else { "$Model/$Mode/$Verb-$Stage" }
        $destination = "$rel/$name"
        $out = Join-Path $root $destination
        $manifest = Join-Path $out 'run.json'
        $runner = "$paper/$Model/run_$($Mode).py"
        $cli = @($Verb, '--preset', 'paper', '--stage', $Stage, '--seed', "$seed", '--device', $Device) + $Options
        if ($WinScore -and $Verb -eq 'run') {
            $cli += '--win-score'
            if ($ScoreGames) { $cli += @('--score-games', "$ScoreGames") }
        }
        Write-Host "[RUN] $name"

        try {
            if ($Runtime -eq 'gnn-wsl') {
                & wsl.exe -d $native.wsl_distribution --exec /usr/bin/env MPLBACKEND=Agg $native.python -B "$wslRoot/$runner" @cli --output "$wslRoot/$destination" | Out-Host
            } elseif ($Runtime -eq 'polygames-wsl') {
                & wsl.exe -d $native.wsl_distribution --exec $native.polygames_python -B "$wslRoot/$runner" @cli --output "$wslRoot/$destination" | Out-Host
            } else {
                & $py -B (Join-Path $root $runner) @cli --output $out | Out-Host
            }
            $code = $LASTEXITCODE

            if (-not (Test-Path -LiteralPath $manifest)) { throw "exit=$code, missing run.json" }
            $info = Read-Json $manifest
            if ($info.status -eq 'blocked') {
                Report $name 'BLOCKED' "$($info.reason) | $manifest"
                return
            }
            if ($info.status -eq 'unsupported') {
                Report $name 'SKIP' "$($info.reason) | $manifest"
                return
            }

            $expected = if ($Verb -eq 'prepare') { 'prepared' } else { 'completed' }
            if ($code -ne 0 -or $info.preset -ne 'paper' -or $info.status -ne $expected) {
                throw "$($info.status): $($info.reason) (exit=$code)"
            }

            Report $name 'OK' $manifest
            return $out
        } catch {
            Report $name 'FAIL' "$($_.Exception.Message) | $out"
        }
    }

    $fitLudii = @'
import json
import os
import re
import sys
from pathlib import Path

from Baseline_Model.Ludii_Hyper_Agents_Reproduction import reproduce as author
from Baseline_Model.Ludii_Hyper_Agents_Reproduction.fit_author import game_key

material, split = map(Path, sys.argv[1:3])
snapshot = author.validate_sources(material)
source = (snapshot / author.JAVA_REFERENCE).read_text(encoding="utf-8")
match = re.search(r"List<String> evalGames = Arrays\.asList\((.*?)\);", source, re.S)
if match is None:
    raise RuntimeError("Missing author evaluation roster")
roster = re.findall(r'"([^"]+)"', match[1])
held = set(map(game_key, roster))
if not held or len(held) != len(roster):
    raise RuntimeError("Invalid author evaluation roster")

fit = author.train(material, java=sys.argv[3], trees=150, exclude_eval_games=True)
if fit["trees"] != 150 or not fit["exclude_eval_games"] or fit["roster_games"] != len(held):
    raise RuntimeError("Fit metadata does not match the requested paper split")

models = snapshot / "Models"
os.chdir(models)
sys.path.insert(0, str(models))
import ModelProcessor as processor

inputs = {}
for kind, table in zip(("agents", "heuristics"), processor.load_target_data(), strict=True):
    filtered = table[~table["GameName"].map(game_key).isin(held)]
    _, _, names = processor.prepare_data(filtered)
    games = sorted(names.tolist())
    detail = fit["inputs"][kind]
    if len(games) != detail["fit_rows"] or detail["overlapping_eval_games"]:
        raise RuntimeError(f"Fit input mismatch for {kind}")
    inputs[kind] = {**detail, "fit_games": games}

split.write_text(json.dumps({
    "preset": "paper", "source_commit": author.COMMIT, "trees": 150,
    "exclude_eval_games": True, "held_out_roster": roster,
    "inputs": inputs, "pmml": fit["pmml"],
}, indent=2) + "\n", encoding="utf-8")

saved = json.loads(split.read_text(encoding="utf-8"))
saved_held = set(map(game_key, saved["held_out_roster"]))
if saved["trees"] != 150 or not saved["exclude_eval_games"] or saved_held != held:
    raise RuntimeError("Saved split metadata does not match the held-out roster")
for kind, rows in saved["inputs"].items():
    if saved_held.intersection(map(game_key, rows["fit_games"])):
        raise RuntimeError(f"Held-out leakage in {kind}")
print(f"Verified {len(saved_held)} held-out games, zero overlap, 150 trees")
'@

    $previousJavaHome = $env:JAVA_HOME
    $env:JAVA_HOME = $windows.java_home
    Push-Location -LiteralPath $root
    try {
        foreach ($model in $models) {
            switch ($model) {
                'Searchless_Chess' {
                    foreach ($mode in @('original', 'project')) {
                        [void](Invoke-Paper $model $mode puzzles @('--game', 'Chess', '--case', '9M'))
                        Report "$model/$mode/train+tournament" 'BLOCKED' 'Run the ChessBench and league steps in PAPER_SUITE.md with their inputs.'
                    }
                }

                'Ludii_Hyper_Agents' {
                    $prep = Invoke-Paper $model original fit @('--java', $java) -Verb prepare
                    $ready = $false
                    if ($prep) {
                        $material = Join-Path $prep 'author_material'
                        $split = Join-Path $prep 'split.json'
                        $evalOptions = @('--checkpoint', $material, '--java', $java, '--ecj', $ecj)
                        Write-Host '[RUN] Ludii_Hyper_Agents/original/fit-heldout-150'
                        try {
                            $fitLudii | & $py -B - $material $split $java | Out-Host
                            if ($LASTEXITCODE -ne 0) { throw "Held-out fit or split check failed (exit=$LASTEXITCODE)" }

                            $verified = Read-Json $split
                            if ($ludiiEvalGame) {
                                $target = $ludiiEvalGame -replace '\.lud$', ''
                                if (($target + '.lud') -notin $verified.held_out_roster) {
                                    throw "$target is absent from the verified split"
                                }
                                $evalOptions += @('--game', $target)
                            }

                            Report 'Ludii_Hyper_Agents/original/fit-heldout-150' 'OK' $split
                            $ready = $true
                        } catch {
                            Report 'Ludii_Hyper_Agents/original/fit-heldout-150' 'FAIL' $_.Exception.Message
                        }
                    }
                    if ($ready) {
                        [void](Invoke-Paper $model original evaluate $evalOptions)
                    } else {
                        Report 'Ludii_Hyper_Agents/original/evaluate' 'SKIP' 'Verified held-out fit required'
                    }

                    $archive = Join-Path $root 'Baseline_Model/FixedOpponents/runs/round_robin_20261124'
                    $projectGames = if ($LudiiProjectGame) { @($LudiiProjectGame) } elseif ($WinScore) {
                        @('Qubic:ludii56', 'GameOfY', 'Hex')
                    } else { @('Qubic:ludii56') }
                    foreach ($game in $projectGames) {
                        $opts = @('--game', $game, '--dataset', $archive)
                        $track = if ($game -ne 'Qubic:ludii56') { $game } else { '' }
                        $fit = Invoke-Paper $model project fit $opts -Track $track
                        if ($fit) {
                            $forests = Join-Path $fit 'forests'
                            [void](Invoke-Paper $model project evaluate ($opts + @('--checkpoint', $forests)) -Track $track)
                        } else {
                            Report "Ludii_Hyper_Agents/project/$game/evaluate" 'SKIP' 'Completed native fit required'
                        }
                    }
                }

                'Dragonchess_CMAES' {
                    [void](Invoke-Paper $model original all @('--case', 'paper', '--game', 'Dragonchess'))
                    Report 'Dragonchess_CMAES/project' 'SKIP' 'Three-layer Dragonchess referee unavailable'
                }

                'Polygames' {
                    $hex = @('--game', 'Hex', '--source-size', '7', '--target-size', '9')
                    Write-Host '[RUN] Polygames/original/CUDA-preflight'
                    $gpuCount = $null
                    try {
                        $probe = @(& wsl.exe -d $native.wsl_distribution --exec $native.polygames_python -B -c 'import torch; print(torch.cuda.device_count())')
                        if ($LASTEXITCODE -ne 0 -or $probe.Count -eq 0 -or $probe[-1] -notmatch '^\s*\d+\s*$') {
                            throw 'Could not read the WSL Polygames CUDA device count'
                        }
                        $gpuCount = [int]$probe[-1]
                    } catch {
                        Report 'Polygames/original' 'BLOCKED' $_.Exception.Message
                    }
                    if ($null -ne $gpuCount) {
                        if ($gpuCount -lt 8) {
                            Report 'Polygames/original' 'BLOCKED' "Requires 8 CUDA devices, WSL reports $gpuCount"
                        } else {
                            if (-not $native.polygames_checkout) {
                                Report 'Polygames/original' 'BLOCKED' 'Set polygames_checkout to the built CUDA checkout in paper-native.json'
                            } else {
                                $options = $hex + @('--checkout', $native.polygames_checkout, '--java', $native.java, '--javac', $native.javac)
                                [void](Invoke-Paper $model original all $options -Runtime 'polygames-wsl' -Device 'cuda:0')
                            }
                        }
                    }
                    [void](Invoke-Paper $model project all $hex)
                }

                'AlphaViT' {
                    $opts = @('--game', 'Othello', '--case', 'transfer', '--source-size', '6', '--target-size', '8', '--compiler', $tcc)
                    foreach ($mode in @('original', 'project')) {
                        [void](Invoke-Paper $model $mode all $opts)
                    }
                }

                'GNN_Hex' {
                    $opts = @('--game', 'Hex', '--case', 'gnn-s', '--source-size', '7', '--target-size', '9')
                    [void](Invoke-Paper $model original 'original-eval' $opts -Runtime 'gnn-wsl')
                    [void](Invoke-Paper $model project 'native-eval' $opts -Runtime 'gnn-wsl')
                    foreach ($mode in @('original', 'project')) {
                        [void](Invoke-Paper $model $mode train $opts -Runtime 'gnn-wsl')
                    }
                    Report 'GNN_Hex/GraphAra' 'BLOCKED' 'Compiled HexAra and MoHex inputs required'
                }

                'Go_Adversary' {
                    $go = @('--game', 'Go')
                    [void](Invoke-Paper $model original match $go)
                    Report 'Go_Adversary/original/victimplay+fit' 'BLOCKED' 'Paper training requires the upstream distributed curriculum'
                    [void](Invoke-Paper $model project match $go)
                    [void](Invoke-Paper $model project selfplay $go)
                }

                'GRUSM_ESP' {
                    Report 'GRUSM_ESP/original' 'BLOCKED' 'Requires the historical Atari runtime and inputs. See PAPER_SUITE.md.'
                    [void](Invoke-Paper $model project all @('--game', 'Othello', '--source-size', '6', '--target-size', '8'))
                }

                'KLENT' {
                    $opponent = Join-Path $root 'Baseline_Model/PGXGo9x9/checkpoints/go_9x9_v0.ckpt'
                    $train = Invoke-Paper $model original train @('--game', 'Go', '--aux', $opponent)
                    if ($train) {
                        try {
                            $info = Read-Json (Join-Path $train 'run.json')
                            $detail = $info.stages.author_pgx_train_and_evaluate.detail
                            $checkpoint = Join-Path $train "checkpoints/go_9x9_$($seed)/final.keras"
                            if ($info.seed -ne $seed -or $info.preset -ne 'paper' -or
                                [IO.Path]::GetFullPath($detail.checkpoint) -ne [IO.Path]::GetFullPath($checkpoint) -or
                                (Get-FileHash -LiteralPath $checkpoint -Algorithm SHA256).Hash -ne $detail.sha256) {
                                throw 'KLENT checkpoint provenance or SHA-256 mismatch'
                            }
                            [void](Invoke-Paper $model project selfplay @('--game', 'Go', '--checkpoint', $checkpoint))
                        } catch {
                            Report 'KLENT/project/selfplay' 'SKIP' $_.Exception.Message
                        }
                    } else {
                        Report 'KLENT/project/selfplay' 'SKIP' 'Completed paper train required'
                    }
                }
            }
        }

        $runRoot = Join-Path $root $rel
        New-Item -ItemType Directory -Force -Path $runRoot | Out-Null
        $rows | Export-Csv -LiteralPath (Join-Path $runRoot 'suite_status.csv') -NoTypeInformation -Encoding utf8BOM
        $rows | Format-Table Run, Status, Detail -AutoSize -Wrap
        Write-Host ('Output: ' + $runRoot)
        $result = Join-Path $root ('results/paper_reproduction/' + (Split-Path -Leaf $runRoot))
        & $py -B -X utf8 (Join-Path $root 'repro/paper_suite/export_results.py') --input $runRoot --output $result
        if ($LASTEXITCODE -ne 0) {
            throw 'The paper result export failed. See the raw outputs and rerun export_results.py.'
        }
        if ($rows | Where-Object Status -EQ 'FAIL') {
            throw 'One or more suite stages failed. See the manifests listed above.'
        }
    } finally {
        Pop-Location
        $env:JAVA_HOME = $previousJavaHome
    }
}
