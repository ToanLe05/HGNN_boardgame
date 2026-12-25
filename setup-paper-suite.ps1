[CmdletBinding()]
param(
    [string]$WslDistribution = 'Ubuntu-24.04',
    [string]$JavaHome,
    [ValidateRange(1, 64)][int]$BuildJobs = 4,
    [switch]$UseExistingWsl,
    [switch]$SkipPythonInstall,
    [switch]$WinScore
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$repo = $PSScriptRoot
$toolDir = Join-Path $repo '.venv/tools'
$python = Join-Path $repo '.venv/Scripts/python.exe'
$portable = Join-Path $repo 'repro/paper_suite'

if (-not $JavaHome) {
    $candidates = @(
        $env:JAVA_HOME
        Get-ChildItem -LiteralPath (Join-Path $env:ProgramFiles 'Eclipse Adoptium') -Directory -Filter 'jdk-21*' -ErrorAction SilentlyContinue |
            Sort-Object Name -Descending | Select-Object -ExpandProperty FullName
        Get-ChildItem -LiteralPath (Join-Path $toolDir 'java') -Directory -ErrorAction SilentlyContinue |
            Select-Object -ExpandProperty FullName
        Get-Command java.exe -ErrorAction SilentlyContinue |
            ForEach-Object { Split-Path -Parent (Split-Path -Parent $_.Source) }
    )
    $JavaHome = $candidates | Where-Object {
        $_ -and (Test-Path -LiteralPath (Join-Path $_ 'bin/server/jvm.dll') -PathType Leaf)
    } | Select-Object -First 1
}
if (-not $JavaHome -or -not (Test-Path -LiteralPath (Join-Path $JavaHome 'bin/server/jvm.dll') -PathType Leaf)) {
    throw 'Install a 64-bit Java 21 distribution and pass -JavaHome with its installation folder.'
}
$JavaHome = (Resolve-Path -LiteralPath $JavaHome).Path
$java = Join-Path $JavaHome 'bin/java.exe'
& $java -version
if ($LASTEXITCODE -ne 0) { throw 'The configured Java runtime failed.' }

if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    if ($SkipPythonInstall) { throw '-SkipPythonInstall requires an existing .venv.' }
    py -3.12 -m venv (Join-Path $repo '.venv')
    if ($LASTEXITCODE -ne 0) { throw 'Install 64-bit Python 3.12 with the Windows py launcher.' }
}

& $python -B -c 'import struct, sys; sys.exit(not (sys.version_info[:2] == (3, 12) and struct.calcsize("P") == 8))'
if ($LASTEXITCODE -ne 0) { throw 'This suite requires Python 3.12 x64. Use a fresh clone or rebuild its .venv with Python 3.12.' }

if (-not $SkipPythonInstall) {
    & $python -m pip install --no-compile -r (Join-Path $portable 'windows-requirements.txt')
    if ($LASTEXITCODE -ne 0) { throw 'Windows dependencies failed to install.' }
}

& $python -B -X utf8 (Join-Path $portable 'setup_assets.py') install
if ($LASTEXITCODE -ne 0) { throw 'Asset preparation failed. See the preceding file or URL.' }
if ($WinScore) {
    & $python -B -X utf8 (Join-Path $portable 'setup_assets.py') fixed
    if ($LASTEXITCODE -ne 0) { throw 'Fixed opponent preparation failed. See the preceding file or URL.' }
}

New-Item -ItemType Directory -Force -Path $toolDir | Out-Null
@{ java_home = $JavaHome; java = $java } | ConvertTo-Json |
    Set-Content -LiteralPath (Join-Path $toolDir 'paper-suite.json') -Encoding utf8NoBOM

if ($UseExistingWsl) {
    if (-not (Test-Path -LiteralPath (Join-Path $toolDir 'paper-native.json') -PathType Leaf)) {
        throw '-UseExistingWsl requires .venv/tools/paper-native.json.'
    }
} else {
    $linuxPaths = @(& wsl.exe --distribution $WslDistribution --exec wslpath -a $repo)
    if ($LASTEXITCODE -ne 0 -or $linuxPaths.Count -ne 1) {
        throw "Could not map the checkout into WSL distribution $WslDistribution."
    }

    $linuxRepo = $linuxPaths[0].Trim()
    & wsl.exe --distribution $WslDistribution --exec bash "$linuxRepo/repro/paper_suite/setup-wsl.sh" "$linuxRepo" "$WslDistribution" "$BuildJobs"
    if ($LASTEXITCODE -ne 0) { throw 'WSL setup failed. See the preceding command.' }
}
& (Join-Path $repo 'run-paper-suite.ps1') -Check -WinScore:$WinScore
