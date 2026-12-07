"""Pinned Git sources and isolated subprocesses for the native paper runners."""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess


GIT = ["git", *([] if os.name != "nt" else ["-c", "http.sslBackend=openssl"])]


def run(argv, *, cwd=None, env=None, capture=False):
    return subprocess.run([str(arg) for arg in argv], cwd=cwd, env=env, check=True,
                          stdout=subprocess.PIPE if capture else None).stdout


def git(repo, *args, capture=False):
    return run([*GIT, "-C", repo, *args], capture=capture)


def pinned_store(folder, url, commit):
    """Fetch a commit and its tree. Individual blobs can be retrieved separately."""
    folder = Path(folder).resolve()
    if not (folder / ".git").is_dir():
        folder.mkdir(parents=True, exist_ok=True)
        git(folder, "init", "--quiet")
        git(folder, "remote", "add", "origin", url)
    origin = git(folder, "remote", "get-url", "origin", capture=True).decode().strip()
    if origin != url:
        raise ValueError(f"Unexpected Git origin for {folder}")
    if os.name == "nt":
        git(folder, "config", "http.sslBackend", "openssl")
    git(folder, "config", "remote.origin.promisor", "true")
    git(folder, "config", "remote.origin.partialclonefilter", "blob:none")
    present = subprocess.run([*GIT, "-C", str(folder), "cat-file", "-e", f"{commit}^{{commit}}"],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if present.returncode:
        git(folder, "fetch", "--quiet", "--no-tags", "--depth=1", "--filter=blob:none", "origin", commit)
    return folder


def export_files(store, commit, files, destination):
    manifest = {}
    for relative in files:
        file = Path(destination) / relative
        data = git(store, "show", f"{commit}:{relative}", capture=True)
        file.parent.mkdir(parents=True, exist_ok=True)
        if file.exists() and file.read_bytes() != data:
            raise FileExistsError(f"Source file changed since prepare: {file}")
        if not file.is_file():
            file.write_bytes(data)
        manifest[relative] = sha256(data).hexdigest()
    return manifest


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)
