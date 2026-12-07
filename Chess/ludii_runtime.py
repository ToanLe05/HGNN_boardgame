"""Chỉ khởi động JVM khi người dùng yêu cầu tạo runtime."""
from dataclasses import dataclass
from pathlib import Path
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class LudiiRuntime:
    game: object
    Context: object
    Trial: object


def _find_jvm(jpype):
    """Ưu tiên Java portable của dự án, sau đó mới dùng Java hệ thống."""
    local_jvms = sorted(
        (PROJECT_ROOT / "tools" / "java").glob("*/bin/server/jvm.dll")
    )
    return str(local_jvms[-1]) if local_jvms else jpype.getDefaultJVMPath()


def create_ludii_runtime(jar_path=None):
    jar_path = (PROJECT_ROOT / "LudiiPythonAI" / "Ludii.jar" if jar_path is None
                else Path(jar_path).resolve())
    if not jar_path.is_file():
        raise FileNotFoundError(f"Ludii JAR not found: {jar_path}")
    import jpype

    with zipfile.ZipFile(jar_path) as jar:
        loader_name = next((name[:-6].replace("/", ".") for name in jar.namelist()
                            if name.endswith("GameLoader.class")), None)
    if loader_name is None:
        raise ValueError("JAR does not contain GameLoader.class")
    if not jpype.isJVMStarted():
        jpype.startJVM(_find_jvm(jpype), "-ea", classpath=[str(jar_path)])
    loader = jpype.JClass(loader_name)
    return LudiiRuntime(loader.loadGameFromName("Chess.lud"),
                        jpype.JClass("other.context.Context"),
                        jpype.JClass("other.trial.Trial"))
