"""Install and verify the runtime assets for the paper suite."""

import argparse
from hashlib import file_digest
from importlib import import_module
import json
import os
from pathlib import Path
import shutil
import sys
from uuid import uuid4
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from Baseline_Model.Paper_Architectures.reproduction_cli import digest, download, extract_once
from Baseline_Model.Paper_Architectures.reproduction_registry import PAPERS

TOOLS = ROOT / ".venv/tools"
CACHE = TOOLS / "paper-cache"
FIXED = ROOT / "Baseline_Model/FixedOpponents"
ROUND_ROBIN = FIXED / "runs/round_robin_20261124"
GO_SOURCE = ROOT / "Baseline_Model/Paper_Architectures/Go_Adversary/upstream"
LUDII_HASH = "248a8bde801f347bc380a4957fdb48012b4bdf234a5591c9bf7479913d73068e"
LUDII_JAR = ROOT / "LudiiPythonAI/Ludii.jar"
FIXED_JAR = FIXED / "_shared/Ludii-1.3.14/upstream/Ludii-1.3.14.jar"
TCC_HASH = "e9cb3e89e20a9efead83cc9e6b100314275634c2f705056da71f424ea9b0cdf0"
TCC_ARCHIVE_HASH = "34a721949a2583fdff725312da092fa0f5f1f284b702e6f811c6954714faabb2"
DOWNLOADS = (
    (LUDII_JAR, "https://ludii.games/downloads/Ludii-1.3.14.jar", LUDII_HASH),
    (CACHE / "ecj.jar",
     "https://repo.maven.apache.org/maven2/org/eclipse/jdt/ecj/3.38.0/ecj-3.38.0.jar",
     "97c566b120009c203a2fc8b291f4a9adbc171cf1ccb70f06f6b4e1828c00ce8e"),
    (ROOT / "Baseline_Model/PGXGo9x9/checkpoints/go_9x9_v0.ckpt",
     "https://drive.usercontent.google.com/download?id=1hXMicBALW3WU43NquDoX4zthY4-KjiVu&export=download&confirm=t",
     "c54820e3c1ac5bc0221ba48da6b6b977a5af4ae4ed035ab08e97c5f8d17e448c"),
    (GO_SOURCE / "match_example.cfg",
     "https://raw.githubusercontent.com/lightvector/KataGo/f2dc582f98a79fefeb11b2c37de7db0905318f4f/cpp/configs/match_example.cfg",
     "698ce5596743b53108f4df2ffa2d0bc7242143530af8cb743ba6f935e90df3c1"),
)
ARCHIVE_FILES = (
    (ROUND_ROBIN / "games.sqlite3", "fc68c577810db5e50f360f8fd90581178bc29f00e7cf5ba57f11dee68f0d613c"),
    (ROUND_ROBIN / "protocol.json", "495c7b81734525f105ba600ae1c3c415ec55a71089dbd744c2f3d0e5adc08711"),
    (GO_SOURCE / "go-attack-a12008625445.zip", PAPERS["Go_Adversary"].archive_hash),
)


def require_hash(path, expected):
    if not path.is_file() or digest(path) != expected:
        raise RuntimeError(f"Missing file or SHA-256 mismatch: {path.relative_to(ROOT)}")


def install():
    for path, expected in ARCHIVE_FILES:
        require_hash(path, expected)
    for path, url, expected in DOWNLOADS:
        print(f"Asset {path.relative_to(ROOT)}", flush=True)
        download(url, path, checksum=expected)
    if not FIXED_JAR.exists():
        FIXED_JAR.parent.mkdir(parents=True, exist_ok=True)
        pending = FIXED_JAR.with_name(f".{FIXED_JAR.name}.{uuid4().hex}.tmp")
        try:
            shutil.copyfile(LUDII_JAR, pending)
            pending.replace(FIXED_JAR)
        finally:
            pending.unlink(missing_ok=True)
    if not (TOOLS / "tcc/tcc.exe").is_file():
        archive = download(
            "https://download.savannah.gnu.org/releases/tinycc/tcc-0.9.27-win64-bin.zip",
            CACHE / "tcc-0.9.27-win64-bin.zip", checksum=TCC_ARCHIVE_HASH,
        )
        extract_once(archive, TOOLS / "tcc", strip_first=True)
    check()


def fixed_assets(*, install):
    """Verify the pinned Chess and Go engine assets, installing if requested."""
    manifest = {entry["path"]: entry for entry in
                json.loads((FIXED / "assets.json").read_text(encoding="utf-8"))}

    def archive(relative):
        entry = manifest[relative]
        destination = CACHE / "fixed-opponents" / Path(relative).name
        original = FIXED / relative
        print(f"Preparing {destination.name}", flush=True)
        if original.is_file():
            require_hash(original, entry["sha256"])
            return original
        if install:
            return download(entry["url"], destination, checksum=entry["sha256"])
        require_hash(destination, entry["sha256"])
        return destination

    stockfish = FIXED / "Chess/Stockfish-19/upstream"
    stockfish_zip = archive("Chess/Stockfish-19/downloads/stockfish-windows-x86-64-universal.zip")
    if install:
        extract_once(stockfish_zip, stockfish)
    with ZipFile(stockfish_zip) as packaged:
        executables = [name for name in packaged.namelist() if name.startswith("stockfish/") and name.endswith(".exe")]
    installed = sorted(p.relative_to(stockfish).as_posix() for p in (stockfish / "stockfish").glob("*.exe"))
    if len(executables) != 1 or installed != executables:
        raise RuntimeError(f"Expected the released Stockfish executable under {stockfish}")
    with ZipFile(stockfish_zip) as packaged, packaged.open(executables[0]) as expected:
        require_hash(stockfish / executables[0], file_digest(expected, "sha256").hexdigest())

    katago = "Go/KataGo-1.18.1/upstream"
    katago_zip = archive("Go/KataGo-1.18.1/downloads/katago-v1.18.1-eigenavx2-windows-x64.zip")
    if install:
        extract_once(katago_zip, FIXED / katago)
    require_hash(FIXED / katago / "katago.exe", manifest[f"{katago}/katago.exe"]["sha256"])
    with ZipFile(katago_zip) as packaged, packaged.open("default_gtp.cfg") as expected:
        require_hash(FIXED / katago / "default_gtp.cfg", file_digest(expected, "sha256").hexdigest())

    weight = "Pachi-12.90/g170e-b15c192-s1672170752-d466197061.bin.gz"
    relative = f"Go/Pachi-12.90/upstream/{weight}"
    target = FIXED / relative
    expected_hash = manifest[relative]["sha256"]
    if install and not target.is_file():
        pachi = archive("Go/Pachi-12.90/downloads/pachi-12.90-win64-avx.zip")
        target.parent.mkdir(parents=True, exist_ok=True)
        pending = target.with_name(f".{target.name}.{uuid4().hex}.tmp")
        try:
            with ZipFile(pachi) as packaged, packaged.open(weight) as stream, pending.open("xb") as output:
                shutil.copyfileobj(stream, output)
            require_hash(pending, expected_hash)
            pending.replace(target)
        finally:
            pending.unlink(missing_ok=True)
    require_hash(target, expected_hash)
    print("[READY] Stockfish 19 and KataGo 1.18.1 g170e-b15 are ready for the fixed panel.", flush=True)


def check():
    if not (ROOT / "MiniHexchess/variants.ini").is_file():
        raise RuntimeError("Missing MiniHexchess/variants.ini. Update the Git checkout before running the paper suite.")
    import_module("MiniHexchess.rules")
    for path, _, expected in DOWNLOADS:
        require_hash(path, expected)
    for path, expected in ARCHIVE_FILES:
        require_hash(path, expected)
    require_hash(FIXED_JAR, LUDII_HASH)
    require_hash(TOOLS / "tcc/tcc.exe", TCC_HASH)
    os.environ.setdefault("KERAS_BACKEND", "jax")
    for name in ("torch", "jax", "haiku", "orbax.checkpoint", "keras", "pgx",
                 "numba", "cma", "sklearn2pmml", "dill", "jpype", "sgfmill", "yaml", "chess"):
        import_module(name)

    from Baseline_Model.Paper_Architectures.Ludii_Hyper_Agents.project_training import evidence

    tracks, _ = evidence(ROUND_ROBIN, 1)
    if "Qubic:ludii56" not in tracks or len(tracks) < 3:
        raise RuntimeError("The fixed archive does not contain the required held-out Qubic track")
    print(f"Verified Windows imports and assets, including {len(tracks)} Ludii tracks.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("install", "check", "fixed", "check-fixed"))
    command = parser.parse_args().command
    if command in ("fixed", "check-fixed"):
        fixed_assets(install=command == "fixed")
    else:
        {"install": install, "check": check}[command]()
