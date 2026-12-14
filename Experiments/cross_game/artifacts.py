"""Write study artifacts without exposing partially written files."""

from contextlib import contextmanager
from pathlib import Path
import json
import os
import tempfile


@contextmanager
def atomic_output(path):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         delete=False, suffix=".tmp") as output:
            temporary = Path(output.name)
            yield output
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_json(path, data):
    with atomic_output(path) as output:
        json.dump(data, output, indent=2, ensure_ascii=False, allow_nan=False)
        output.write("\n")
