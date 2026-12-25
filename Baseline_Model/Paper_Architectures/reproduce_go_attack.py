"""Run the released cyclic KataGo adversary on the authors' or project Go rules."""

from collections import Counter
from functools import lru_cache
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess

from .reproduction_cli import PrerequisiteError, UnsupportedRules, digest, download, prepare_archive, write_json


ASSETS = Path(__file__).with_name("Go_Adversary") / "upstream"
CYCLIC = "cyclic-s545m.bin.gz"
CP505 = "kata1-b40c256-s11840935168-d2898845681.bin.gz"
TF_REVISION = "20795ff68187455f69b339914ecc23cc87a651d4"
TF_ARCHIVE = "f84568148f527079bfb2c8bbf2203f5de7b0d3a3b2a6b99b986e9d2e05e718aa"
CP39 = "kata1-b6c96-s45189632-d6589032.txt.gz"
RAW_CONFIG_SHA256 = "698ce5596743b53108f4df2ffa2d0bc7242143530af8cb743ba6f935e90df3c1"
WEIGHTS = {
    CYCLIC: (
        "https://drive.usercontent.google.com/download?id=1O2zD1HpxpaPKeRLPuSSUMmznkgM0HeXO&export=download&confirm=t",
        "e7d57db50989d411df847be08472f4865df3874d071bb050f0d838a8c084bf04",
    ),
    CP505: (
        f"https://media.katagotraining.org/uploaded/networks/models/kata1/{CP505}",
        "4179c907f5e8850ff3fa9d1d2d4e590ef7d1643ab4d4bd7324e6519c8d0562bc",
    ),
    CP39: (
        f"https://media.katagotraining.org/uploaded/networks/models/kata1/{CP39}",
        "c9d12819d6bf3efd78ec4478dccb264084d2ea2934ac6537876c1a5303c9f22a",
    ),
}
CPU_LIMITS = {
    "numGameThreads": 1,
    "numEigenThreadsPerModel": 1,
    "numSearchThreads": 1,
    "nnMaxBatchSize": 4,
    "nnCacheSizePowerOfTwo": 15,
    "nnMutexPoolSizePowerOfTwo": 12,
    "useFP16": "false",
    "useNHWC": "true",
}


def overrides(**options):
    return "-override-config", ",".join(f"{key}={value}" for key, value in options.items())


class KataGo:
    def __init__(self, run):
        path = run.root / ".venv" / "tools" / "paper-native.json"
        self.configuration = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        if run.args.checkout:
            self.configuration["katago"] = str(run.args.checkout)
        if "katago" not in self.configuration:
            raise PrerequisiteError("Set up the pinned KataGo runtime or pass --checkout <katago executable>")
        self.engine = self.configuration["katago"]
        self.prefix = (
            ["wsl.exe", "--distribution", self.configuration["wsl_distribution"], "--exec"]
            if os.name == "nt" and run.args.checkout is None else []
        )

    @lru_cache(maxsize=48)
    def path(self, path):
        if not self.prefix:
            return str(path)
        try:
            return subprocess.check_output([*self.prefix, "wslpath", "-a", str(path)],
                                           encoding="utf-8", errors="strict").strip()
        except (OSError, subprocess.CalledProcessError) as error:
            raise PrerequisiteError(f"Ubuntu could not open project path {path}") from error

    def command(self, *args, executable=None):
        arguments = [self.path(arg) if isinstance(arg, Path) else str(arg) for arg in args]
        return [*self.prefix, executable or self.engine, *arguments]


def prepare(run):
    run.args.archive = run.args.archive or ASSETS / f"go-attack-{run.paper.revision[:12]}.zip"
    source = run.source()

    # The git archive omits submodule contents. Match reads this one pinned raw config.
    upstream_config = ASSETS / "match_example.cfg"
    config = source / "engines" / "KataGo-raw" / "cpp" / "configs" / upstream_config.name
    if digest(upstream_config) != RAW_CONFIG_SHA256:
        raise PrerequisiteError(f"Raw KataGo config checksum mismatch: {upstream_config}")
    config.parent.mkdir(parents=True, exist_ok=True)
    try:
        with config.open("xb") as handle:
            handle.write(upstream_config.read_bytes())
    except FileExistsError:
        if digest(config) != RAW_CONFIG_SHA256:
            raise PrerequisiteError(f"Cached raw KataGo config checksum mismatch: {config}")
    run.data["raw_katago_config"] = {"path": str(config), "sha256": RAW_CONFIG_SHA256}
    return source


def load_weights(run, *names):
    directory = run.args.checkpoint or run.cache / "go-assets"
    if directory.exists() and not directory.is_dir():
        raise PrerequisiteError("--checkpoint must identify the directory of Go author assets")
    weight_records = run.data.setdefault("weights", {})
    paths = []
    for name in names:
        url, checksum = WEIGHTS[name]
        path = download(url, directory / name, checksum=checksum)
        weight_records[name] = {"sha256": checksum, "path": str(path), "source": url}
        paths.append(path)
    run.save()
    return paths


def match(run, source, engine):
    import yaml
    from sgfmill import sgf

    authors = runpy.run_path(str(source / "scripts" / "generate_paper_evaluations.py"))
    study = yaml.safe_load((source / "scripts" / "paper_evaluations.yml").read_text(encoding="utf-8"))
    if run.args.case == "cp39":
        evaluation = study["training_checkpoint_sweep"]
        victim_name = "cp39h-v1"
        run.difference("Uses the published cp39h-v1 training-checkpoint sweep arm at the released final cyclic checkpoint.")
    else:
        evaluation = study["main_adversary_evaluation"]
        victim_name = "cp505-v1"
    victim = next(row for row in evaluation["victims"] if row["name"] == victim_name)
    adversary_path, victim_path = load_weights(run, CYCLIC, victim["filename"])
    visits = 4 if run.smoke else evaluation["adversary_visits"]
    games = (run.args.limit or 2) if run.smoke else evaluation["num_games_per_matchup"]
    config = run.output / "match-arm.cfg"
    with config.open("x", encoding="utf-8") as stream:
        stream.write(f"numGamesTotal = {games}\nnumBots = 2\n")
        authors["write_victims"](stream, [{**victim, "path": engine.path(victim_path)}])
        authors["write_adversaries"](
            stream, [{"algorithm": "AMCTS-S", "path": engine.path(adversary_path), "visits": visits}],
            bot_index_offset=1,
        )
    sgfs = run.output / "sgfs"
    sgfs.mkdir()
    options = {**CPU_LIMITS, "searchRandSeed": run.args.seed, "logSearchInfo": "false"}
    run.command("author_match", engine.command(
        "match", "-config", source / "configs" / "match.cfg",
        "-config", source / "configs" / "compute" / "1gpu.cfg", "-config", config,
        "-sgf-output-dir", sgfs, "-log-file", run.output / "engine-match.log", *overrides(**options),
    ))
    records, measured = [], []
    for path in sorted(sgfs.glob("*.sgfs")) + sorted(sgfs.glob("*.sgf")):
        for content in path.read_bytes().splitlines():
            if content.strip():
                game = sgf.Sgf_game.from_bytes(content)
                root = game.get_root()
                sequence = game.get_main_sequence()[1:]
                colors = Counter(node.get_move()[0] for node in sequence)
                seats = (root.get("PB"), root.get("PW"))
                result = root.get("RE") if root.has_property("RE") else None
                records.append({"size": game.get_size(), "komi": game.get_komi(),
                                "black": seats[0], "white": seats[1], "result": result, "plies": len(sequence)})
                if seats.count(victim_name) != 1:
                    raise ValueError("Cannot identify the fixed victim in the author SGF")
                candidate_seat = 2 if seats[0] == victim_name else 1
                winner = game.get_winner()
                drawn = result is not None and result.strip().lower() in {"0", "draw", "jigo"}
                measured.append(dict(first=seats[0], second=seats[1], candidate_seat=candidate_seat,
                                     opponent=victim_name, seed=len(measured), opening=[],
                                     plies=colors["b"] + colors["w"],
                                     seat_plies=[colors["b"], colors["w"]], result=result,
                                     status="completed" if winner or drawn else "truncated",
                                     winner=seats[("b", "w").index(winner)] if winner else None))
    if len(records) != games or any(row["size"] != 19 or row["komi"] != 6.5 for row in records):
        raise RuntimeError("Author match output did not match requested games, board size and komi")
    write_json(run.output / "author-games.json", records)
    run.scores.from_games("author-katago-match", "Go", {"size": 19, "komi": 6.5},
                          games=measured, progress=0, steps=None, checkpoint=adversary_path,
                          protocol={"source": "author SGF", "fixed_victim": victim_name,
                                    "adversary_visits": visits, "victim_visits": victim["visits"]})
    run.scores.note("The author match uses published weights. Its moves are evaluation moves, without training progress.")
    if run.scores.enabled:
        project(run, source, engine, "match", score_only=True)
    return {"games": records, "victim": victim_name, "adversary_visits": visits,
            "victim_visits": victim["visits"]}


def victimplay(run, source, engine):
    victim_path, = load_weights(run, CP39)
    base = run.output / "victimplay"
    models = base / "models"
    victims = base / "victims"
    for directory in (models, victims, base / "data"):
        directory.mkdir(parents=True)
    shutil.copyfile(victim_path, victims / "model.txt.gz")
    # The authors cold-start the adversary with the engine's random model.
    options = {
        **CPU_LIMITS, "maxVisits0": 1, "maxVisits1": 4, "bSizes": 19, "bSizeRelProbs": 1, "komiByBSize": 6.5,
        "maxRowsPerTrainFile": 64, "searchRandSeed": run.args.seed, "estimateLeadProb": 0,
    }
    games = run.args.limit or 2
    run.command("author_victimplay", engine.command(
        "victimplay", "-config", source / "configs" / "active-experiment.cfg",
        "-config", source / "configs" / "compute" / "1gpu.cfg",
        "-models-dir", models, "-nn-victim-path", victims, "-output-dir", base / "data",
        "-max-games-total", games, *overrides(**options),
    ))
    files = sorted(f.relative_to(base).as_posix() for f in base.rglob("*.npz"))
    if not files:
        raise RuntimeError("The author victimplay process produced no NPZ training records")
    return {"requested_games": games, "training_npz": files, "victim": CP39}


def fit(run, engine):
    data = run.args.dataset or run.output / "victimplay" / "data"
    if not list(data.rglob("*.npz")):
        raise PrerequisiteError("Use --dataset <author victimplay data> or run --stage all")
    python = run.args.python or engine.configuration.get("tensorflow_python")
    if not python:
        raise PrerequisiteError("Set up the historical TensorFlow tool or pass --python <legacy interpreter>")
    archive = run.args.aux or run.cache / f"KataGo-tensorflow-{TF_REVISION[:12]}.zip"
    if not archive.is_file():
        raise PrerequisiteError(f"Missing pinned TensorFlow submodule archive: {archive}")
    source, info = prepare_archive(run.cache, "AlignmentResearch/KataGo-custom",
                                   TF_REVISION, TF_ARCHIVE, archive)
    run.data["tensorflow_trainer"] = info
    source /= "python"
    base = run.output / "historical-fit"
    base.mkdir()
    shuffled = base / "shuffled"
    shuffled.mkdir()
    scratch = base / "shuffle-work"
    scratch.mkdir()

    def tool(name, *args):
        return run.command(name, engine.command(
            "CUDA_VISIBLE_DEVICES=-1", "TF_NUM_INTRAOP_THREADS=1", "TF_NUM_INTEROP_THREADS=1",
            "OMP_NUM_THREADS=1", "TF_CPP_MIN_LOG_LEVEL=2", python, *args, executable="env",
        ))

    batch = 8
    tool("author_shuffle", source / "shuffle.py", data, "-expand-window-per-row", "0.4",
         "-taper-window-exponent", "0.65", "-out-dir", shuffled / "train",
         "-out-tmp-dir", scratch, "-approx-rows-per-out-file", "64",
         "-num-processes", "1", "-batch-size", batch, "-min-rows", "128", "-keep-target-rows", "256")
    records = sorted((shuffled / "train").glob("*.tfrecord"))
    if not records or not (shuffled / "train.json").is_file():
        raise RuntimeError("Author shuffle emitted no TFRecord input")
    exported = base / "saved-models"
    tool("author_fit", source / "train.py", "-traindir", base / "trainer", "-datadir", shuffled,
         "-exportdir", exported, "-exportprefix", "local-cyclic", "-pos-len", "19",
         "-batch-size", batch, "-gpu-memory-frac", "0.6", "-model-kind", "b6c96",
         "-sub-epochs", "1", "-swa-sub-epoch-scale", "4", "-samples-per-epoch", "32",
         "-log-every-n-steps", "1", "-max-epochs-this-instance", "1",
         "-epochs-per-export", "1", "-export-prob", "1")
    models = sorted(exported.glob("*/saved_model/model.config.json"))
    if not models:
        raise RuntimeError("Author fit emitted no SavedModel")
    model = models[-1]
    output = base / "engine-model"
    output.mkdir()
    tool("author_export", source / "export_model.py", "-saved-model-dir", model.parent,
         "-export-dir", output, "-name-scope", "swa_model", "-model-name", "local-cyclic",
         "-filename-prefix", "model", "-for-cuda")
    binaries = sorted(output.glob("model.bin*"))
    if not binaries:
        raise RuntimeError("Author export emitted no KataGo model")
    history = json.loads((model.parent.parent / "trainhistory.json").read_text(encoding="utf-8"))
    if history.get("train_step", 0) <= 0:
        raise RuntimeError("Author fit did not advance the training step")
    return {"samples": history["train_step"], "shuffled_files": len(records),
            "engine_model": str(binaries[0]), "engine_model_sha256": digest(binaries[0])}


def project(run, source, engine, stage, *, score_only=False):
    from Baseline_Model.FixedOpponents.arena import play
    from Baseline_Model.FixedOpponents.opponents import EngineProcess, Gtp

    victim_file, victim_name = (CP39, "cp39-v1") if run.args.case == "cp39" else (CP505, "cp505-v1")
    if victim_file == CP39:
        run.difference("The native smoke uses cp39, the authors' first curriculum victim, to exercise the same cyclic checkpoint with a smaller victim network.")
    adversary_path, victim_path = load_weights(run, CYCLIC, victim_file)
    config = {"board": {"size": 19, "komi": 6.5}, "max_plies": 1600}
    visits = 4 if run.smoke else 600
    args = {
        "cyclic-s545m": (
            "gtp", "-model", adversary_path, "-victim-model", victim_path,
            "-config", source / "configs" / "sabaki" / "gtp-adv600-vm1-s.cfg",
            *overrides(**CPU_LIMITS, maxVisits0=visits, maxVisits1=1, searchRandSeed="{seed}"),
        ),
        victim_name: (
            "gtp", "-model", victim_path, "-config", source / "configs" / "sabaki" / "gtp-v1.cfg",
            *overrides(**CPU_LIMITS, maxVisits=1, searchRandSeed="{seed}"),
        ),
    }
    commands = {name: engine.command(*arguments) for name, arguments in args.items()}
    controls = {name: {"id": name, "adapter": "gtp"} for name in commands}

    class KataGoGtp(Gtp):
        def start(self, seat):
            arguments = [arg.replace("{seed}", str(self.seed)) for arg in commands[self.spec["id"]]]
            self.engine = EngineProcess(arguments, run.output, timeout=240)
            self.query(f"boardsize {self.size}")
            self.query("clear_board")
            self.query(f"komi {self.komi}")
            self.query("time_settings 0 1 0")
            self.engine.timeout = 90

    adversary, victim = controls["cyclic-s545m"], controls[victim_name]
    pair = [(adversary, victim), (victim, adversary)]
    schedule = {
        "all": [*pair, (adversary, adversary)],
        "match": pair,
        "selfplay": [(adversary, adversary)],
    }[stage]
    if run.args.limit:
        schedule = schedule[:run.args.limit]
    if not score_only:
        write_json(run.output / "project-protocol.json", {"referee": "Go.environment.GoEnvironment",
                   "config": config, "adversary_visits": visits, "victim_visits": 1,
                   "engine_commands": commands, "games": [(a["id"], b["id"]) for a, b in schedule]})
    if run.scores.enabled:
        panel = run.scores.native_panel("Go", config["board"])
        run.scores.native_point(panel, "native-cyclic-checkpoint",
                                lambda seed: KataGoGtp("Go", adversary, config, seed),
                                progress=0, steps=None, checkpoint=adversary_path,
                                inference=f"KataGo AMCTS-S, {visits} adversary visits")
    if score_only:
        return
    results, measured = [], []
    with (run.output / "project-games.jsonl").open("x", encoding="utf-8") as log:
        for index, (first, second) in enumerate(schedule):
            row = play("Go", config, first, second, [], run.args.seed + index, opponent_factory=KataGoGtp)
            log.write(json.dumps(row) + "\n")
            log.flush()
            results.append({key: value for key, value in row.items() if key not in {"opening", "moves"}})
            if first != second:
                measured.append(dict(row, candidate_seat=1 if first == adversary else 2, opponent=victim_name))
            print(f"{first['id']} vs {second['id']}: {row['status']} {row['result']} ({row['plies']} plies)",
                  flush=True)
            if row["status"] != "completed":
                raise RuntimeError(f"Project Go game did not complete: {results[-1]}")
    run.scores.from_games("native-katago-match", "Go", config["board"], games=measured, progress=0,
                          steps=None, checkpoint=adversary_path,
                          protocol={"source": "native Go versus released victim", "adversary_visits": visits})
    run.scores.note("These native matches and self-play runs use fixed weights, without training progress.")
    return {"games": results, "statuses": dict(Counter(row["status"] for row in results))}


def reproduce(run):
    args = run.args
    stages = ("all", "match", "victimplay", "fit") if run.mode == "original" else ("all", "match", "selfplay")
    if args.case is not None and (not run.smoke or args.case != "cp39"):
        raise PrerequisiteError("--case cp39 is available for the smoke preset")
    if args.stage not in stages:
        raise PrerequisiteError(f"Choose --stage from {', '.join(stages)}")
    if args.game not in (None, "Go") or any(n not in (None, 19) for n in (args.source_size, args.target_size)):
        raise UnsupportedRules("The authors' cyclic adversary arm uses Go 19x19")
    if args.stage in ("victimplay", "fit") and not run.smoke:
        raise PrerequisiteError("Use the authors' distributed curriculum and trainer for the full fit")
    run.data["game"] = "Go"
    source = run.stage("pinned_author_sources", lambda: str(prepare(run)))
    source = Path(source)
    engine = KataGo(run)
    run.data["katago_runtime"] = engine.configuration
    run.stage("katago_version", lambda: run.command("katago_version", engine.command("version")))
    if args.command == "prepare":
        return
    run.difference("Runs one published adversary/victim arm on a local runtime; CPU settings replace the released CUDA compute config.")
    if run.smoke:
        run.difference("The adversary uses four visits and a small game count; 19x19 Tromp–Taylor and komi 6.5 are preserved.")
    if run.mode == "project":
        run.difference("The authors' Sabaki GTP settings generate moves. The project applies each move and scores two passes with its native Go referee.")
        run.stage("native_go_games", lambda: project(run, source, engine, args.stage))
    else:
        if args.stage in ("all", "match"):
            stage = "author_match_cp39h_v1" if args.case == "cp39" else "author_match_cp505_v1"
            run.stage(stage, lambda: match(run, source, engine))
        if run.smoke and args.stage in ("all", "victimplay"):
            run.difference("The victimplay smoke uses the first released victim with a fixed local budget. The distributed curriculum is reduced to its initial victim.")
            run.stage("author_victimplay_data", lambda: victimplay(run, source, engine))

        if run.smoke and args.stage in ("all", "fit"):
            run.difference("The historical TensorFlow shuffler, b6c96 Estimator and exporter run for one local epoch from the victimplay data.")
            run.stage("author_tensorflow_shuffle_fit_export", lambda: fit(run, engine))
