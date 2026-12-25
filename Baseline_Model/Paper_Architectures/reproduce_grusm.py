"""The author GSP evolutionary algorithm on Atari or native Othello."""

from configparser import ConfigParser
from copy import deepcopy
from importlib import import_module
from pathlib import Path
import os
import random
import sys

from .reproduction_cli import PrerequisiteError, UnsupportedRules, digest, write_json
from .reproduction_registry import ATARI
from .reproduction_scores import Player, milestones


def original(run, source):
    args = run.args
    if run.scores is not None:
        run.scores.note("The author Atari objective is single-agent episodic return, without head-to-head win-score.")
    if args.game and args.game not in ATARI:
        raise UnsupportedRules("Choose one of the eight published Atari games")
    required = {"driver": "simulator_condor.py", "roms": list(ATARI),
                "repeat_probability": .25, "evaluations": 100, "trials_per_evaluation": 5}
    run.stage("author_driver", lambda: dict(required, checksum=digest(source / required["driver"])))
    if args.command == "prepare":
        return
    if os.name == "nt" or not args.config or not args.checkout or not args.python:
        raise PrerequisiteError(
            "Atari needs POSIX Python 2, author FIFO ALE/object detector, lawful ROMs, Condor, "
            "and a paper .ini. Provide --checkout, --python and --config."
        )
    # The source release's setup script refers to authors' private asset paths.
    # Require the user-provided runnable checkout to agree on all algorithms.
    files = ("GSP.py", "ReuseNetwork.py", "Subpopulation.py", "simulator_condor.py",
             "simulator_job.py", "simulator.py")
    for filename in files:
        local, archived = args.checkout / filename, source / filename
        if not local.is_file() or digest(local) != digest(archived):
            raise PrerequisiteError(f"Different public simulator/algorithm file: {filename}")
    cfg = ConfigParser()
    if not cfg.read(args.config):
        raise PrerequisiteError("Cannot read the supplied Atari configuration")
    if not cfg.getboolean("task", "atari"):
        raise PrerequisiteError("--config must describe an Atari experiment")
    if not run.smoke:
        if (cfg.getint("evolution", "num_generations") != 200 or cfg.getint("evolution", "population_size") != 100
                or cfg.getint("evolution", "num_evals_per_net") != 5 or cfg.getfloat("ale", "drop_rate") != .25):
            raise PrerequisiteError("The supplied Atari configuration differs from the published main budget")
    if not (args.checkout / "images" / cfg.get("task", "game")).is_dir():
        raise PrerequisiteError("The expected object templates are missing")
    run.difference("The full Atari configuration and ROM/object detector assets must come from the original experimental setup.")
    run.stage("atari_evolution", lambda: run.command(
        "atari_evolution", [run.python, args.checkout / "simulator_condor.py", "-o", run.output, "-l",
                            args.case or "grusm_esp", args.config], cwd=args.checkout,
    ))


def import_port(source, target):
    """Translate Python-2 imports/prints while preserving the author GA operations."""
    from lib2to3.refactor import RefactoringTool

    target.mkdir()
    tool = RefactoringTool(["lib2to3.fixes.fix_print", "lib2to3.fixes.fix_imports"])
    for name in ("ReuseNetwork", "Subpopulation", "GSP"):
        code = (source / f"{name}.py").read_text(encoding="utf-8")
        if not code.endswith("\n"):
            code += "\n"
        translated = str(tool.refactor_string(code, name))
        if name == "GSP":
            translated = translated.replace("self.populationSize/2", "self.populationSize//2")
        (target / f"{name}.py").write_text(translated, encoding="utf-8")
    sys.path.insert(0, str(target))
    try:
        return import_module("GSP")
    finally:
        sys.path.remove(str(target))


def evolve(run, author, size, source_network, *, generations, population, trials, recruits, key, seed):
    import numpy as np
    from Othello.environment import OthelloEnvironment
    from Othello.rules import Board

    config = ConfigParser()
    config.read_dict({
        "evolution": {"population_size": str(population), "mutation_stdev": ".2", "stag_threshold": "15",
                      "random_replace_rate": ".25", "num_initial_recruits": str(recruits + bool(source_network))},
        "topology": {"reuse_input_to_input": "false", "reuse_input_to_hidden": "true",
                     "hidden_self_loops": "true"},
        "task": {"atari": "false"},
    })
    np.random.seed(seed)
    engine = author.GSP(size * size + 1, size * size + 1, [source_network] if source_network else [], config)

    def select(net, board, legal):
        net.setInputs(np.asarray((*board.points, int(board.turn)), dtype=float))
        net.activate()
        value = net.readOutputs()
        return max(legal, key=lambda move: value[size*size if move == "pass" else int(move)])

    def evaluate(net, seat, randomizer):
        env = OthelloEnvironment(Board(size=size))
        moves = 0
        net.clearCharges()
        while (outcome := env.board.outcome()) is None:
            board, legal = env.board, env.board.legal_moves
            if board.turn == seat:
                decision = select(net, board, legal)
            else:
                decision = randomizer.choice(legal)
            env.step(decision)
            moves += 1
        return (0 if outcome.winner is None else 1 if outcome.winner == seat else -1), moves

    trace = []
    panel = run.scores.native_panel("Othello", {"size": size}) if run.scores.enabled else None
    checkpoints = milestones(generations)
    cumulative_plies = 0

    def measure(network, generation):
        weights = run.output / f"{key}_gen_{generation:04d}.npz"
        np.savez_compressed(weights, weights=network.edgeWeights, bias=network.nodeBias)

        def factory(_seed):
            candidate = deepcopy(network)
            candidate.clearCharges()
            return Player(lambda board, _history, legal: select(candidate, board, legal))

        run.scores.native_point(panel, key, factory, progress=generation,
                                steps=cumulative_plies, checkpoint=weights.name,
                                inference="greedy evolved recurrent network")

    best = None
    best_value = float("-inf")
    for gen in range(generations):
        scores = []
        total_plies = 0
        for index in range(population):
            network = engine.testNet(index)
            if panel is not None and gen == index == 0:
                measure(network, 0)
            results = []
            for trial in range(trials):
                seat = trial % 2 == 0
                rng = random.Random(seed + 1009 * gen + trial)
                result, moves = evaluate(network, seat, rng)
                results.append(result)
                total_plies += moves
            fitness = sum(results) / len(results)
            engine.evaluate(fitness, index)
            scores.append(fitness)
            if fitness > best_value:
                best, best_value = deepcopy(network), fitness
        engine.nextGen()
        cumulative_plies += total_plies
        trace.append({"generation": gen + 1, "candidate_scores": scores,
                      "games": population * trials, "moves": total_plies, "best_fitness": best_value,
                      "training_environment_steps": cumulative_plies})
        if panel is not None and gen + 1 in checkpoints:
            measure(best, gen + 1)
    if best is None:
        raise RuntimeError("ESP selected no candidate")
    np.savez_compressed(run.output / f"{key}_weights.npz", weights=best.edgeWeights, bias=best.nodeBias)
    write_json(run.output / f"{key}.json", {"trace": trace, "board_size": size, "reused": bool(source_network),
                                          "weights_sha256": digest(run.output / f"{key}_weights.npz")})
    return best, {"generations": len(trace), "games": generations * population * trials,
                  "best": best_value, "history": f"{key}.json"}


def project(run, source):
    a = run.args
    if a.stage != "all":
        raise PrerequisiteError("Run scratch, transfer and random-source together via --stage all")
    sizes = (a.source_size or 6, a.target_size or 8)
    if any(n not in (6, 8) for n in sizes) or sizes[0] == sizes[1]:
        raise UnsupportedRules("Native GRUSM bridge currently compares Othello 6 and 8")
    run.data["native_referee"] = "Othello/environment.py + Othello/rules.py"
    run.data["board_sizes"] = sizes
    run.difference("Atari object planes, joystick, sticky actions and reward are replaced with native Othello positions, legal moves and paired terminal scores.")
    run.difference("Author subpopulations, candidate assembly, replacement, mutation and recurrent activation are reused through a Python 3 translation.")
    run.difference("The frozen random-source control is drawn in the same hidden shape as the best source.")
    if a.command == "prepare":
        run.stage("portable_esp_source", lambda: {"files": ["GSP.py", "ReuseNetwork.py", "Subpopulation.py"]})
        return
    try:
        author = import_port(source, run.output / "python3")
    except ModuleNotFoundError as error:
        raise PrerequisiteError("The Python 3 translation uses Python 3.12's lib2to3") from error
    generations, population, trials = (2, 4, 2) if run.smoke else (200, 100, 5)
    options = dict(generations=generations, population=population, trials=trials, recruits=2, seed=a.seed)
    best_src = None

    def fit_source():
        nonlocal best_src
        best_src, details = evolve(run, author, sizes[0], None, key="source", **options)
        return details

    run.stage("scratch_source", fit_source)
    random_donor = deepcopy(best_src)
    import numpy as np

    rng = np.random.default_rng(a.seed + 1)
    mask = random_donor.edgeWeights != 0
    random_donor.edgeWeights[mask] = rng.standard_normal(mask.sum())
    hidden = slice(random_donor.hiddenStart, random_donor.outputStart)
    random_donor.nodeBias[hidden] = rng.standard_normal(len(random_donor.nodeBias[hidden])).tolist()
    for key, donor in (("scratch", None), ("transfer", best_src), ("random_source", random_donor)):
        donor_hash = best_src.edgeWeights.copy()
        run.stage(key, lambda: evolve(run, author, sizes[1], donor, key=key, **options)[1])
        np.testing.assert_array_equal(best_src.edgeWeights, donor_hash)


def reproduce(run):
    source = run.source()
    if run.mode == "original":
        original(run, source)
    else:
        project(run, source)
