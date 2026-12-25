#!/usr/bin/env bash
set -euo pipefail

project=$1
distro=$2
jobs=$3
here="$project/repro/paper_suite"
runtime="$HOME/.cache/hgnn-boardgame/paper-suite-v1"
prefix="$runtime/native"
bin="$runtime/bin"
mamba="$bin/micromamba"
katago_revision=960cf2c6131b1145465a6539cb7581dd9430bc80
source_dir="$runtime/src/KataGo-custom"

if [[ $(uname -m) != x86_64 ]] || ! grep -qw avx2 /proc/cpuinfo; then
    echo 'The pinned WSL profile requires x86-64 with AVX2.' >&2
    exit 1
fi
for utility in curl git tar bzip2; do
    if ! command -v "$utility" >/dev/null; then
        echo 'In Ubuntu run: sudo apt-get update && sudo apt-get install -y curl git ca-certificates bzip2' >&2
        exit 1
    fi
done

mkdir -p "$bin" "$runtime/src"
export MAMBA_ROOT_PREFIX="$runtime/mamba"
if [[ ! -x "$mamba" ]]; then
    curl -fL --retry 3 'https://micro.mamba.pm/api/micromamba/linux-64/2.10.0' |
        tar -xj --strip-components=1 -C "$bin" bin/micromamba
fi

if [[ ! -x "$prefix/bin/python" ]]; then
    "$mamba" create -y -p "$prefix" --file "$here/wsl-linux-64.lock"
fi
"$mamba" run -p "$prefix" python -m pip install -r "$here/wsl-requirements.txt"

if [[ ! -d "$source_dir/.git" ]]; then
    mkdir -p "$source_dir"
    git -C "$source_dir" init
    git -C "$source_dir" remote add origin https://github.com/AlignmentResearch/KataGo-custom.git
fi
if [[ $(git -C "$source_dir" remote get-url origin) != https://github.com/AlignmentResearch/KataGo-custom.git ]]; then
    echo 'KataGo checkout origin differs from the pinned upstream.' >&2
    exit 1
fi
if ! git -C "$source_dir" rev-parse --verify HEAD >/dev/null 2>&1; then
    git -C "$source_dir" fetch --depth=1 origin "$katago_revision"
    git -C "$source_dir" checkout --detach FETCH_HEAD
fi
if [[ $(git -C "$source_dir" rev-parse HEAD) != "$katago_revision" ]]; then
    echo 'KataGo checkout revision differs from the suite revision.' >&2
    exit 1
fi
if ! git -C "$source_dir" apply --ignore-space-change --reverse --check "$here/katago-eigen.patch" 2>/dev/null; then
    git -C "$source_dir" apply --ignore-space-change --check "$here/katago-eigen.patch"
    git -C "$source_dir" apply --ignore-space-change "$here/katago-eigen.patch"
fi

torch_cmake=$("$mamba" run -p "$prefix" python -c 'from torch.utils import cmake_prefix_path; print(cmake_prefix_path)')
"$mamba" run -p "$prefix" cmake -S "$source_dir/cpp" -B "$runtime/build-katago" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=$prefix;$torch_cmake" \
    -DCMAKE_C_COMPILER="$prefix/bin/cc" -DCMAKE_CXX_COMPILER="$prefix/bin/c++" \
    -DUSE_BACKEND=EIGEN -DBUILD_DISTRIBUTED=0 -DUSE_TCMALLOC=0 -DNO_GIT_REVISION=1
"$mamba" run -p "$prefix" cmake --build "$runtime/build-katago" --parallel "$jobs"

cat > "$bin/hgnn-python" <<'PYTHON_WRAPPER'
#!/usr/bin/env bash
set -euo pipefail
prefix=$(cd -- "$(dirname -- "$0")/../native" && pwd)
export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$prefix/bin:$PATH"
export JAVA_HOME="$prefix/lib/jvm"
exec "$prefix/bin/python" "$@"
PYTHON_WRAPPER

cat > "$bin/hgnn-katago" <<'KATAGO_WRAPPER'
#!/usr/bin/env bash
set -euo pipefail
runtime=$(cd -- "$(dirname -- "$0")/.." && pwd)
export LD_LIBRARY_PATH="$runtime/native/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$runtime/build-katago/katago" "$@"
KATAGO_WRAPPER
chmod +x "$bin/hgnn-python" "$bin/hgnn-katago"

"$bin/hgnn-python" -B -c 'import torch, graph_tool.all, torch_sparse, torch_scatter, jpype; print(jpype.getDefaultJVMPath())'
"$bin/hgnn-katago" version
"$bin/hgnn-python" -B - "$project" "$distro" "$runtime" "$katago_revision" <<'CONFIG'
import hashlib
import json
from pathlib import Path
import sys
from uuid import uuid4

project, distro, runtime, revision = sys.argv[1:]
target = Path(project) / ".venv/tools/paper-native.json"
target.parent.mkdir(parents=True, exist_ok=True)
previous = json.loads(target.read_text(encoding="utf-8-sig")) if target.exists() else {}
same_distro = previous.get("wsl_distribution") == distro
python = str(Path(runtime) / "bin/hgnn-python")
with (Path(runtime) / "build-katago/katago").open("rb") as stream:
    binary_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
config = {
    "wsl_distribution": distro,
    "python": python,
    "katago": str(Path(runtime) / "bin/hgnn-katago"),
    "katago_revision": revision,
    "katago_backend": "EIGEN CPU",
    "katago_binary_sha256": binary_sha256,
    "polygames_python": (previous.get("polygames_python") if same_distro else None) or python,
    "polygames_checkout": (previous.get("polygames_checkout") if same_distro else None) or "",
    "java": str(Path(runtime) / "native/lib/jvm/bin/java"),
    "javac": str(Path(runtime) / "native/lib/jvm/bin/javac"),
}
pending = target.with_name(f".paper-native-{uuid4().hex}.tmp")
try:
    pending.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    pending.replace(target)
finally:
    pending.unlink(missing_ok=True)
print(f"Saved WSL runtime configuration in {target}")
CONFIG
