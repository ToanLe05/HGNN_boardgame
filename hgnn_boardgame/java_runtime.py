"""Start optional Ludii Java only on request, using a portable project runtime."""
from pathlib import Path
import os
ROOT=Path(__file__).resolve().parents[1]

def ensure_jvm(jar,work=None,jvm=None):
    import jpype
    jar=Path(jar).resolve()
    if not jar.is_file():raise FileNotFoundError(jar)
    if jpype.isJVMStarted():return
    work=Path(work or ROOT/'outputs/cache/java').resolve();work.mkdir(parents=True,exist_ok=True)
    if jvm is None:
        candidates=sorted((ROOT/'tools/java').glob('*/bin/server/jvm.dll')) if os.name=='nt' else []
        jvm=str(candidates[-1]) if candidates else jpype.getDefaultJVMPath()
    jpype.startJVM(str(jvm),'-ea','-Djava.awt.headless=true',f'-Djava.io.tmpdir={work}',f'-Duser.home={work}',classpath=[str(jar)])
