"""Wire the existing Dragonfish and Hyper-Agent reproduction implementations."""

from pathlib import Path
import json
import shutil

from .reproduction_cli import PrerequisiteError, digest, write_json


def dragonfish(run):
    from Baseline_Model.Dragonfish_CMAES_Reproduction import reproduce as author

    args = run.args
    if args.game not in (None, "Dragonchess"):
        raise PrerequisiteError("Dragonfish expects historical three-layer Dragonchess")
    if args.stage not in ("all", "fit", "swiss"):
        raise PrerequisiteError("Use --stage all, fit or swiss")
    cfg = author.options(run.smoke)
    cfg["seed"] = args.seed
    cfg["objective"] = args.case or "paper"
    if args.config:
        requested = json.loads(args.config.read_text(encoding="utf-8"))
        if not requested.keys() <= cfg.keys():
            raise PrerequisiteError("Unknown Dragonfish budget field")
        cfg.update(requested)
    if cfg["objective"] not in ("paper", "historical"):
        raise PrerequisiteError("Use --case paper or historical")
    run.data["resolved_budget"] = cfg
    run.difference("The public paper omits CMA-ES seed, population and generation count. The resolved budget is recorded.")
    if cfg["objective"] == "paper":
        run.difference("Paper objective includes opponents and both seats, signed material and the correct Scarlet search direction.")
    else:
        run.difference("Historical code uses the random-only Gold objective and its public evaluator.")
    if run.smoke:
        run.difference("Two-king fixture near the draw limit, shallow search, one CMA-ES generation and one Swiss round.")
    if args.command == "prepare":
        run.stage("historical_rules", lambda: {"source": author.SOURCE,
                                              "agents": list(author.PARTICIPANTS)})
        return
    if args.stage == "swiss":
        if not args.checkpoint or not args.checkpoint.is_file():
            raise PrerequisiteError("Supply a fitted dragonfish.json via --checkpoint")
        checkpoint = args.checkpoint
    else:
        destination = run.output / "fit"
        run.stage("heuristic_transfer_and_cma_es", lambda: author.fit(destination, settings=cfg, smoke=run.smoke))
        checkpoint = destination / "dragonfish.json"
    if args.stage in ("all", "swiss"):
        run.stage("swiss_tournament", lambda: author.swiss(checkpoint, run.output / "swiss", overrides=cfg))
        run.data["tournament_path"] = "swiss"


def prepare_hyper(run, destination, author):
    snapshot = run.source()
    if destination.exists():
        return author.validate_sources(destination)
    names = ["README.md", *(f"Models/{file}" for file in author.PYTHON_FILES),
             *(f"Models/data/input/{file}" for file in author.INPUTS)]
    names += [file.relative_to(snapshot).as_posix() for file in (snapshot / "Agents" / "src").rglob("*.java")]
    names += [file.relative_to(snapshot).as_posix() for file in (snapshot / "Agents" / "lib").glob("*.jar")]
    hashes = {}
    for name in sorted(set(names)):
        file = snapshot / name
        target = destination / "author" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(file, target)
        hashes[name] = digest(target)
    write_json(destination / "sources.json", {"repo": author.URL, "commit": author.COMMIT,
                                            "sha256": hashes})
    return author.validate_sources(destination)


def hyper_original(run):
    from Baseline_Model.Ludii_Hyper_Agents_Reproduction import reproduce as author

    a = run.args
    if a.stage not in ("all", "fit", "evaluate"):
        raise PrerequisiteError("Use --stage all, fit or evaluate")
    directory = a.checkpoint or run.output / "author_material"
    run.stage("author_inputs", lambda: {
        "path": str(prepare_hyper(run, directory, author)), "revision": author.COMMIT,
    })
    run.difference("Public sub-agent RF data have 649 labelled games. The paper describes 460.")
    run.difference("The harness uses the provided CSV result sink adapter in place of MySQL.")
    if a.command == "prepare":
        return
    if run.smoke:
        run.difference("Three trees, two games for the selected agent and a reduced turn limit.")
    if a.stage in ("all", "fit"):
        run.stage("fit_author_forests", lambda: author.train(
            directory, python=run.python, java=run.java, trees=3 if run.smoke else 150,
            exclude_eval_games=False, agent_training_list=a.config,
        ))
    if a.stage in ("all", "evaluate"):
        if not (directory / "train.json").is_file():
            raise PrerequisiteError("Supply --checkpoint pointing to a completed original fit")
        game = a.game if not a.game or a.game.endswith(".lud") else a.game + ".lud"
        group = (game,) if game else ("Agon.lud",) if run.smoke else ()
        run.stage("author_evaluation", lambda: author.evaluate(
            directory, output=run.output / "evaluation", java=run.java, javac=a.javac,
            compiler_jar=a.ecj, games=group, agents=(a.case or "Portfolio",) if run.smoke else (),
            playouts=(a.limit or 2) if run.smoke else 50, turn_limit=160 if run.smoke else 1000,
        ))


def hyper_project(run):
    from Baseline_Model.Paper_Architectures.Ludii_Hyper_Agents import project_training as native

    a = run.args
    if a.stage not in ("all", "fit", "evaluate"):
        raise PrerequisiteError("Use --stage all, fit or evaluate")
    run.difference("The project bridge has three eligible components and uses project labelled paired matches.")
    run.difference("Features and component searches use Ludii 1.3.14; every played action and terminal result is adjudicated by the native project environment.")
    source = a.dataset or native.DEFAULT_RUN
    if not source.is_dir():
        raise PrerequisiteError("A completed FixedOpponents round-robin archive is required")
    tracks, _ = native.evidence(source, 1)
    if len(tracks) < 3:
        raise PrerequisiteError("Require at least two eligible training tracks and one held-out track")
    track = a.game or ("Qubic:ludii56" if "Qubic:ludii56" in tracks else next(iter(tracks)))
    if track not in tracks:
        raise PrerequisiteError(f"No qualifying paired data for {track}; eligible: {', '.join(tracks)}")
    run.data["resolved_track"] = track
    run.data["native_referee"] = f"{track.split(':')[0]}/environment.py"
    run.stage("paired_training_data", lambda: {"eligible_tracks": list(tracks), "held_out": track})
    if a.command == "prepare":
        return
    model = a.checkpoint or run.output / "forests"
    heuristic_pairs = 0 if run.smoke else 1
    if run.smoke:
        run.difference("The smoke fits only the agent RF. The optional heuristic RF is not exercised.")
    if a.stage in ("all", "fit"):
        run.stage("fit_native_forests", lambda: native.fit(
            model, held_out=[track], run=source, trees=3 if run.smoke else 150,
            heuristic_pairs=heuristic_pairs, seed=69,
        ))
    if a.stage in ("all", "evaluate"):
        if not (model / "metadata.json").is_file():
            raise PrerequisiteError("Supply --checkpoint from the project fit")
        run.stage("native_paired_evaluation", lambda: native.evaluate(
            model, track, output=run.output / "evaluation", pairs=(a.limit or 1) if run.smoke else 25,
            seed=a.seed, budget={"seconds": 0.04, "iterations": 2} if run.smoke else {"seconds": 1.0},
        ))


def reproduce(run):
    if run.model == "Dragonchess_CMAES":
        dragonfish(run)
    elif run.mode == "original":
        hyper_original(run)
    else:
        hyper_project(run)
