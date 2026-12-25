"""Shared CLI and run provenance for original and project paper runners."""

from argparse import ArgumentParser
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
from http.client import IncompleteRead
from importlib import import_module
from pathlib import Path, PurePosixPath
import json
import os
import shutil
import subprocess
import sys
from time import perf_counter, sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import uuid4
from zipfile import ZipFile

from .reproduction_registry import PAPERS


class PrerequisiteError(RuntimeError):
    pass


class UnsupportedRules(PrerequisiteError):
    pass


def digest(path):
    value = sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def write_json(path, data):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=2, allow_nan=False)
            file.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def download(url, destination, *, checksum=None, max_bytes=512 * 1024 * 1024):
    destination = Path(destination)
    if not destination.is_file():
        temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.part")
        destination.parent.mkdir(parents=True, exist_ok=True)
        request = Request(url, headers={"User-Agent": "boardgame-paper-reproduction"})
        try:
            for delay in (1, 3, None):
                try:
                    with urlopen(request, timeout=45) as stream, temporary.open("xb") as file:
                        total = 0
                        for block in iter(lambda: stream.read(1024 * 1024), b""):
                            total += len(block)
                            if total > max_bytes:
                                raise PrerequisiteError(f"Download exceeds the bound for {url}")
                            file.write(block)
                    break
                except (URLError, TimeoutError, ConnectionError, IncompleteRead) as error:
                    retryable = not isinstance(error, HTTPError) or error.code in (408, 429, 500, 502, 503, 504)
                    if delay is None or not retryable:
                        raise PrerequisiteError(
                            f"Could not retrieve {url} ({error}). "
                            f"Place the verified download at {destination} or pass the matching local asset."
                        ) from error
                    temporary.unlink(missing_ok=True)
                    sleep(delay)
            if checksum and digest(temporary) != checksum:
                raise PrerequisiteError(f"Source SHA-256 mismatch for {url}")
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
    if checksum and digest(destination) != checksum:
        raise PrerequisiteError(f"Cached download failed SHA-256 check: {destination}")
    return destination


def unpack(path, root, *, strip_first=False):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=False)
    with ZipFile(path) as archive:
        for member in archive.infolist():
            parts = PurePosixPath(member.filename).parts
            if (not parts or ".." in parts or "\\" in member.filename
                    or any(":" in part for part in parts)):
                raise ValueError(f"Unsafe archive path: {member.filename}")
            selected = parts[1:] if strip_first else parts
            target = root.joinpath(*selected).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"Path escapes the selected workspace: {member.filename}")
            if not member.is_dir():
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as src, target.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
    return root


def extract_once(archive, destination, *, strip_first=False, stamp=None):
    destination = Path(destination)
    if not destination.exists():
        pending = destination.with_name(f".{destination.name}.{uuid4().hex}.extracting")
        try:
            unpack(archive, pending, strip_first=strip_first)
            if stamp:
                write_json(pending / ".paper-source.json", stamp)
            try:
                pending.rename(destination)
            except OSError:
                if not destination.is_dir():
                    raise
        finally:
            if pending.is_dir():
                shutil.rmtree(pending)
    if stamp:
        record = destination / ".paper-source.json"
        if not record.is_file() or json.loads(record.read_text(encoding="utf-8")) != stamp:
            raise PrerequisiteError(f"A different extraction is already at {destination}")
    return destination


def prepare_archive(cache, repository, revision, checksum=None, given_archive=None):
    """Use a public commit archive and verify checked-in SHA-256 pins."""
    name = repository.split("/")[-1]
    cache = Path(cache)
    archive = (Path(given_archive) if given_archive else
               download(f"https://codeload.github.com/{repository}/zip/{revision}",
                        cache / f"{name}-{revision[:12]}.zip", checksum=checksum))
    actual = digest(archive)
    if checksum and actual != checksum:
        raise PrerequisiteError(f"Unexpected archive at {archive}")
    dest = cache / f"{name}-{revision[:12]}"
    stamp = {"repository": repository, "revision": revision, "archive_sha256": actual}
    return extract_once(archive, dest, strip_first=True, stamp=stamp), stamp


@contextmanager
def execute_in(directory):
    old = Path.cwd()
    os.chdir(directory)
    try:
        yield
    finally:
        os.chdir(old)


class Run:
    def __init__(self, model, mode, args, output):
        self.model, self.mode, self.args, self.output = model, mode, args, output
        self.root = args.project_root
        self.smoke = args.preset == "smoke"
        self.paper = PAPERS[model]
        installed_cache = self.root / ".venv" / "tools" / "paper-cache"
        project_cache = self.root / "outputs" / "paper_reproduction" / "cache"
        self.cache = args.cache or (installed_cache if installed_cache.is_dir() else project_cache)
        bundled_compiler = self.cache / "ecj.jar"
        if os.name == "nt" and args.ecj is None and bundled_compiler.is_file():
            args.ecj = bundled_compiler
        self.data = {
            "model": model, "environment_mode": mode, "preset": args.preset,
            "paper": self.paper.article, "source": self.paper.source_url,
            "seed": args.seed, "requested_stage": args.stage, "game": args.game,
            "status": "running", "stages": {}, "differences_from_paper": [],
        }
        from .reproduction_scores import WinScores

        self.scores = WinScores(self) if args.command == "run" else None

    def save(self):
        write_json(self.output / "run.json", self.data)

    def difference(self, description):
        self.data["differences_from_paper"].append(description)

    def stage(self, name, fn):
        entry = {"status": "running"}
        self.data["stages"][name] = entry
        self.save()
        started = perf_counter()
        try:
            result = fn()
        except Exception as error:
            status = "unsupported" if isinstance(error, UnsupportedRules) else (
                "blocked" if isinstance(error, (PrerequisiteError, ModuleNotFoundError)) else "failed")
            entry.update(status=status, reason=str(error), seconds=perf_counter() - started)
            self.save()
            raise
        entry.update(status="completed", detail=result, seconds=perf_counter() - started)
        self.save()
        return result

    @property
    def python(self):
        return self.args.python or sys.executable

    @property
    def java(self):
        if self.args.java:
            return str(self.args.java)
        if os.name == "nt":
            for directory in (self.root / ".venv" / "tools", self.root / "tools"):
                candidates = sorted((directory / "java").glob("*/bin/java.exe"))
                if candidates:
                    return str(candidates[-1])
        return "java"

    def source(self, *, archive_hash=None, cache=None):
        src, info = prepare_archive(cache or self.cache, self.paper.repository, self.paper.revision,
                                    archive_hash or self.paper.archive_hash, self.args.archive)
        self.data["source_artifact"] = {**info, "directory": str(src)}
        self.save()
        return src

    def command(self, title, argv, *, cwd=None, python_paths=(), stdin=None, env_extra=None):
        env = os.environ.copy()
        paths = [*python_paths, self.root]
        if env.get("PYTHONPATH"):
            paths.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(map(str, paths))
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        if env_extra:
            env.update(env_extra)
        arguments = list(map(str, argv))
        log_path = self.output / f"{title}.log"
        with log_path.open("x", encoding="utf-8") as log:
            try:
                result = subprocess.run(arguments, cwd=cwd, env=env, text=True, input=stdin,
                                        stdout=log, stderr=subprocess.STDOUT, check=False)
            except FileNotFoundError as error:
                raise PrerequisiteError(f"Cannot launch {arguments[0]}") from error
        self.data.setdefault("commands", []).append(
            {"argv": arguments, "cwd": str(cwd), "log": log_path.name, "exit": result.returncode})
        self.save()
        if result.returncode:
            raise RuntimeError(f"Exit {result.returncode} from {title}; see {log_path}")
        return {"log": log_path.name, "exit": result.returncode}


def parser(model, mode):
    p = ArgumentParser(description=f"{model} reproducibility runner on {mode} rules")
    p.add_argument("command", choices=("plan", "prepare", "run"), nargs="?", default="plan")
    p.add_argument("--preset", choices=("smoke", "paper"), default="smoke")
    p.add_argument("--stage", default="all", help="See the study report for model-specific stages")
    p.add_argument("--game", help="Original game label or native project track, e.g. Hex or Qubic:ludii56")
    p.add_argument("--source-size", type=int)
    p.add_argument("--target-size", type=int)
    p.add_argument("--case", help="Model-specific arm, schedule or role")
    p.add_argument("--seed", type=int, default=1729)
    p.add_argument("--output", type=Path)
    p.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--cache", type=Path)
    p.add_argument("--archive", type=Path, help="Existing pinned GitHub source archive")
    p.add_argument("--checkout", type=Path, help="An existing runtime checkout, when required")
    p.add_argument("--aux", type=Path, help="Existing auxiliary archive/repository or bootstrap data")
    p.add_argument("--checkpoint", type=Path, help="Author checkpoint or directory of author assets")
    p.add_argument("--dataset", type=Path, help="Existing data directory or published input file")
    p.add_argument("--config", type=Path, help="Reproduction configuration file (model-specific)")
    p.add_argument("--compiler", help="C compiler for AlphaViT, e.g. gcc or zig")
    p.add_argument("--java")
    p.add_argument("--javac", default="javac")
    p.add_argument("--ecj", type=Path)
    p.add_argument("--python", help="Interpreter for the upstream child process")
    p.add_argument("--device", default="cpu")
    p.add_argument("--limit", type=int, help="Smoke-only limit on puzzles or games")
    p.add_argument("--win-score", action="store_true", help="Evaluate supported checkpoints against a fixed panel")
    p.add_argument("--score-games", type=int, help="Even games per opponent (2 smoke, 100 paper)")
    p.add_argument("--score-opponent", action="append", help="Select a fixed roster ID or Random/UCT. Repeat as needed.")
    p.add_argument("--score-max-plies", type=int, help="Ply cap for evaluation after the paired opening")
    return p


def plan(model, mode, args):
    paper = PAPERS[model]
    return {
        "model": model, "environment_mode": mode, "paper": paper.article, "revision": paper.revision,
        "source": paper.source_url, "author_environment_and_rule_source": paper.authors_environment,
        "project_supported_families": paper.project_games, "stages": paper.stages,
        "published_budget": paper.full_budget, "requested_game": args.game, "preset": args.preset,
        "requested_stage": args.stage,
    }


def main(model, mode, argv=None):
    p = parser(model, mode)
    args = p.parse_args(argv)
    for field in ("project_root", "output", "cache", "archive", "checkout", "aux",
                  "checkpoint", "dataset", "config", "ecj"):
        value = getattr(args, field)
        if value:
            setattr(args, field, value.resolve())
    if args.limit is not None and (args.limit <= 0 or args.preset == "paper"):
        p.error("--limit requires a positive number and --preset smoke")
    if any(x is not None and x < 1 for x in (args.source_size, args.target_size)):
        p.error("Board sizes must be positive")
    if args.score_games is not None and (args.score_games < 2 or args.score_games % 2):
        p.error("--score-games must be an even integer of at least 2")
    if args.score_max_plies is not None and args.score_max_plies < 1:
        p.error("--score-max-plies must be positive")
    if args.score_opponent and len(set(args.score_opponent)) != len(args.score_opponent):
        p.error("Choose each --score-opponent at most once")
    if any(x is not None for x in (args.score_games, args.score_opponent, args.score_max_plies)) and not args.win_score:
        p.error("Use --win-score with the fixed-panel options")
    if args.command == "plan":
        value = plan(model, mode, args)
        if args.output:
            args.output.mkdir(parents=True, exist_ok=False)
            write_json(args.output / "plan.json", value)
        print(json.dumps(value, indent=2, ensure_ascii=False))
        return 0

    if not (args.project_root / "Baseline_Model" / "FixedOpponents" / "roster.json").is_file():
        p.error("Unexpected project root; pass --project-root")
    output = args.output or args.project_root / "outputs" / "paper_reproduction" / (
        f"{model}.{mode}.{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')}")
    output.mkdir(parents=True, exist_ok=False)
    run = Run(model, mode, args, output)
    run.save()
    try:
        if mode == "project":
            game = args.game.split(":")[0] if args.game else None
            supported = PAPERS[model].project_games
            if not supported:
                raise UnsupportedRules("The original Dragonchess target has no native project environment")
            if game is not None and game not in supported:
                raise UnsupportedRules(f"{game} is outside the implemented native bridge for {model}")
            if args.game and ":" in args.game and model != "Ludii_Hyper_Agents":
                raise UnsupportedRules("Use --source-size and --target-size for board dimensions")
        module_name = {
            "AlphaViT": "reproduce_alphavit", "Searchless_Chess": "reproduce_searchless",
            "GNN_Hex": "reproduce_gnn_hex", "GRUSM_ESP": "reproduce_grusm",
            "Polygames": "reproduce_polygames", "Dragonchess_CMAES": "reproduce_existing",
            "Ludii_Hyper_Agents": "reproduce_existing", "Go_Adversary": "reproduce_go_attack",
            "KLENT": "reproduce_klent",
        }[model]
        module = import_module("." + module_name, __package__)
        module.reproduce(run)
        run.data["status"] = "prepared" if args.command == "prepare" else "completed"
        exit_code = 0
    except UnsupportedRules as error:
        run.data.update(status="unsupported", reason=str(error))
        exit_code = 2
    except (PrerequisiteError, ModuleNotFoundError) as error:
        run.data.update(status="blocked", reason=str(error))
        exit_code = 2
    except Exception as error:
        import traceback

        (output / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
        run.data.update(status="failed", reason=str(error), traceback="error.log")
        exit_code = 1
    finally:
        if run.scores is not None:
            run.scores.finish(run.data["status"])
        run.save()
        print(f"{run.data['status']}: {output / 'run.json'}")
        if "reason" in run.data:
            print(run.data["reason"])
    return exit_code
