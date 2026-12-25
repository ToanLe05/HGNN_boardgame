"""Train and run the authors' RF/PMML and native Ludii Hyper-Agents code."""

import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from Baseline_Model.paper_reproduction_support import export_files, git, pinned_store, run, write_json


URL = "https://github.com/thom1135/ludii-hyper-agents.git"
COMMIT = "ca62e10c55e7150186c19612d169802ecc7bdc27"
FOLDER = Path(__file__).resolve().parent
INPUTS = ("gameAgents.csv", "gameHeuristics.csv", "gameConceptsCompilation.csv", "gameLudemes.csv")
PYTHON_FILES = ("CreatePMMLs.py", "ModelProcessor.py", "DataProcessor.py", "requirements.txt")
JAVA_ROOT = "Agents/src/"
JAVA_REFERENCE = JAVA_ROOT + "experiments/utils/EvalDataUtility.java"


def prepare(root, *, source_cache=None):
    root = Path(root).resolve()
    artifacts = root / "author"
    git_root = pinned_store(source_cache or root / "source_git", URL, COMMIT)
    tree = git(git_root, "ls-tree", "-r", "--name-only", COMMIT, capture=True).decode().splitlines()
    files = ["README.md", *(f"Models/{name}" for name in PYTHON_FILES),
             *(f"Models/data/input/{name}" for name in INPUTS)]
    files += [path for path in tree if
              (path.startswith(JAVA_ROOT) and path.endswith(".java"))
              or (path.startswith("Agents/lib/") and path.endswith(".jar"))]
    manifest = export_files(git_root, COMMIT, files, artifacts)
    write_json(root / "sources.json", dict(repo=URL, commit=COMMIT, sha256=manifest))
    return artifacts


def validate_sources(root):
    recorded = json.loads((root / "sources.json").read_text(encoding="utf-8"))
    if recorded["commit"] != COMMIT or recorded["repo"] != URL:
        raise ValueError("Hyper-Agents sources have a different provenance")
    for relative, expected in recorded["sha256"].items():
        if sha256((root / "author" / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Hyper-Agents source changed: {relative}")
    return root / "author"


def train(root, *, python=sys.executable, java="java", trees=150,
          exclude_eval_games=False, agent_training_list=None):
    if type(trees) is not int or trees < 1:
        raise ValueError("trees must be positive")
    root = Path(root).resolve()
    author = validate_sources(root)
    data = author / "Models"
    path = author / "Agents/src/agents/models"
    path.mkdir(parents=True, exist_ok=True)
    names = ("agents.pmml", "heuristics.pmml")
    metadata = root / "fit_inputs.json"
    args = [python, "-B", FOLDER / "fit_author.py", author, trees, metadata]
    if exclude_eval_games:
        args.append("--exclude-eval-games")
    if agent_training_list is not None:
        args += ["--agent-training-list", Path(agent_training_list).resolve(strict=True)]
    env = os.environ.copy()
    java_path = Path(java)
    if java_path.is_file():
        resolved_java = java_path.resolve()
        env["JAVA_HOME"] = str(resolved_java.parent.parent)
        env["PATH"] = str(resolved_java.parent) + os.pathsep + env.get("PATH", "")
    lock = root / "fit.lock"
    with lock.open("x"):
        pass
    try:
        for name in names:
            if (path / name).exists():
                raise FileExistsError(path / name)
        try:
            run(args, cwd=data, env=env)
            details = json.loads(metadata.read_text(encoding="utf-8"))
            report = dict(trees=trees, seed=69, **details,
                          pmml={name: sha256((path / name).read_bytes()).hexdigest() for name in names})
            write_json(root / "train.json", report)
            return report
        except BaseException:
            for name in names:
                (path / name).unlink(missing_ok=True)
            metadata.unlink(missing_ok=True)
            raise
    finally:
        lock.unlink(missing_ok=True)


def _compile(root, author, java, javac, compiler_jar):
    classes = root / "classes"
    classes.mkdir(exist_ok=True)
    generated = root / "generated"
    generated.mkdir(exist_ok=True)
    original = (author / JAVA_REFERENCE).read_text(encoding="utf-8")
    rosters = [re.search(rf"public static final List<String> {name} = Arrays\.asList\(.*?\);",
                         original, re.S).group(0) for name in ("evalAgents", "evalGames")]
    sink = (FOLDER / "CsvEvalDataUtility.java.in").read_text(encoding="utf-8")
    custom = generated / "EvalDataUtility.java"
    custom.write_text(sink.replace("// UPSTREAM_LISTS", "\n".join(rosters)), encoding="utf-8")
    src = author / JAVA_ROOT
    source_file = src / "experiments/EvalAgentGameSet.java"
    text = source_file.read_text(encoding="utf-8")
    declaration = "final int numPlayers = game.players().count();"
    if text.count(declaration) != 1:
        raise RuntimeError("Unexpected Ludii evaluation player-count declaration")
    instrumented = generated / source_file.name
    instrumented.write_text(text.replace(declaration, declaration +
        "\n        experiments.utils.EvalDataUtility.recordPlayerCount(gameName, numPlayers);"), encoding="utf-8")
    sources = list((src / "agents").rglob("*.java"))
    sources += [src / item for item in ("experiments/EvalHyperAgents.java",
                                        "experiments/utils/EvalResults.java", "utils/HyperAgentFactory.java")]
    sources += [custom, instrumented, FOLDER / "CsvEvaluation.java"]
    libraries = sorted((author / "Agents/lib").glob("*.jar"))
    libpath = os.pathsep.join(map(str, libraries))
    compiler = [java, "-jar", Path(compiler_jar).resolve(), "-21"] if compiler_jar else [javac, "--release", "21"]
    run(compiler + ["-proc:none", "-encoding", "UTF-8", "-cp", libpath, "-d", classes, *sources])
    # PMML files are classpath resources rooted at Agents/src, separate from .class files.
    return os.pathsep.join([str(classes), str(src), libpath])


def evaluate(root, *, output, java="java", javac="javac", compiler_jar=None, games=(), agents=(),
             playouts=50, turn_limit=1000):
    if any(type(value) is not int or value < 1 for value in (playouts, turn_limit)):
        raise ValueError("Positive playout/turn budgets are required")
    root = Path(root).resolve()
    output = Path(output).resolve()
    author = validate_sources(root)
    trained = json.loads((root / "train.json").read_text(encoding="utf-8"))
    for name, checksum in trained["pmml"].items():
        if sha256((author / JAVA_ROOT / "agents/models" / name).read_bytes()).hexdigest() != checksum:
            raise ValueError(f"PMML has changed since fitting: {name}")
    output.mkdir(parents=True, exist_ok=False)
    classpath = _compile(root, author, java, javac, compiler_jar)
    command = [java, "-Djava.awt.headless=true", f"-Dreproduction.output={output}", "-cp",
               classpath, "experiments.CsvEvaluation", playouts, turn_limit]
    for game in games:
        command.extend(("--game", game))
    for agent in agents:
        command.extend(("--agent", agent))
    write_json(output / "protocol.json", dict(repo=URL, commit=COMMIT, playouts=playouts,
                                              turn_limit=turn_limit, games=list(games), agents=list(agents),
                                              trees=trained["trees"], training=trained, result_sink="local CSV"))
    with (output / "runtime.log").open("x", encoding="utf-8") as log:
        subprocess.run([str(arg) for arg in command], stdout=log, stderr=subprocess.STDOUT, check=True)
    outcomes = []
    if (output / "games.csv").is_file():
        with (output / "games.csv").open(encoding="utf-8", newline="") as file:
            fields = ("game", "agent", "iteration", "score", "plies", "end_type",
                      "heuristic", "selected_agent", "ensemble_size", "players")
            outcomes = list(csv.DictReader(file, fieldnames=fields))
    with (output / "groups.csv").open(encoding="utf-8", newline="") as file:
        fields = ("game", "agent", "game_index", "agent_index", "status", "games", "mean")
        groups = list(csv.DictReader(file, fieldnames=fields))
    report = dict(played=len(outcomes), groups=groups, games=outcomes)
    write_json(output / "report.json", report)
    return report
