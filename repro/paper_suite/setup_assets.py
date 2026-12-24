"""Install and verify the runtime assets for the paper suite."""

import argparse
from importlib import import_module
import os
from pathlib import Path
import shutil
import sys
from uuid import uuid4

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


def check():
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
    parser.add_argument("command", choices=("install", "check"))
    if parser.parse_args().command == "install":
        install()
    else:
        check()
