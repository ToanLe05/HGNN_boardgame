"""Reproduce the 25-factor Dragonfish CMA-ES method on historical Dragonchess."""

from contextlib import contextmanager
import importlib.util
import json
from math import inf, isfinite, log
from pathlib import Path
import random
from time import time

import numpy as np

from Baseline_Model.Paper_Architectures.Dragonchess_CMAES.trainable import (
    DragonAdapter, PIECES, SMOKE_BOARD, encode_move,
)


SOURCE = "https://github.com/joconno2/DragonchessAI/tree/444777988be6a2597d961f70665b7bd7fa695dd3"
UPSTREAM = Path(__file__).with_name("upstream_baselines")
PRE = [-log(2)] * 14 + [1., 1., .5, .5, .1, 1., 1., .5, .5, 1., .1]
PARTICIPANTS = ("Dragonfish evolved", "Jackman", "Gygax", "Dragonfish pre",
                "Random 1", "Random 2", "Random 3", "Random 4")


def options(smoke=False):
    return dict(iterations=1 if smoke else 2, population=5, pairs=1,
                train_seconds=0.015 if smoke else 5., rounds=1 if smoke else 50,
                seconds=0.015 if smoke else 3., depth=1 if smoke else 5,
                max_plies=8 if smoke else 1000, seed=1729,
                board=SMOKE_BOARD if smoke else {}, objective="paper")


def write(path, record):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def baseline_module(name):
    path = UPSTREAM / (name.lower() + ".py")
    spec = importlib.util.spec_from_file_location("reproduction_" + name.lower(), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextmanager
def material_variant(evo, enabled):
    """Preserve the historical evaluator and optionally activate signed material."""
    original = evo.piece_value_mg

    def signed_component(pos, pv, sq=None):
        if sq is not None:
            piece = int(evo.board_at(pos, sq.layer, sq.y, sq.x))
            return float(pv[piece]) if piece in PIECES else 0.
        board = pos["board"]
        return sum(float(pv[piece]) * int(np.count_nonzero(board == piece)) for piece in PIECES)

    if enabled:
        evo.piece_value_mg = signed_component
    try:
        yield
    finally:
        evo.piece_value_mg = original


def make_move(adapter, board, legal, player, coefficients, settings, rng, seconds):
    game = board.native
    if player.startswith("Random"):
        return rng.choice(legal), False
    side = 1 if board.turn else -1
    state = (game.board.copy(), side)
    if player in ("Jackman", "Gygax"):
        author = settings["baseline_modules"][player]
        _, move = author.iterative_deepening(state, min(settings["depth"], 3), side,
                                            game.state_history, time_limit=seconds)
    else:
        evo = adapter.evaluator
        pv, positional = evo.decode_vector(coefficients)
        if settings["objective"] == "historical":
            _, move = evo.iterative_deepening(state, min(settings["depth"], 3), side, game.state_history,
                                             time_limit=seconds, weights_mg=positional, pv=pv)
        else:
            # The source wrapper always maximizes, including Scarlet. Preserve
            # its search tree and use the player's side for the root polarity.
            start = time()
            evo.transposition_table.clear()
            move = None
            for depth in range(1, settings["depth"] + 1):
                try:
                    _, candidate = evo.alphabeta(
                        state, depth, -inf, inf, board.turn, side, game.state_history,
                        start_time=start, time_limit=seconds, weights_mg=positional, pv=pv,
                    )
                except evo.TimeOutException:
                    break
                if candidate is not None:
                    move = candidate
    if move is not None and encode_move(move) in legal:
        return encode_move(move), False
    return rng.choice(legal), True


def match(adapter, names, vectors, settings, seed, *, seconds, opening=()):
    board = adapter.board()
    for move in opening:
        adapter.push(board, move)
    seat_plies = [0, 0]
    rng = random.Random(seed)
    fallbacks = 0
    stop = None
    for _ in range(settings["max_plies"]):
        seat = 0 if board.turn else 1
        legal = adapter.legal_names(board)
        if not legal:
            stop = "no_move"
            break
        move, fallback = make_move(adapter, board, legal, names[seat], vectors[seat], settings, rng, seconds)
        adapter.push(board, move)
        seat_plies[seat] += 1
        fallbacks += fallback
        if adapter.outcome(board) is not None:
            break
    outcome = adapter.outcome(board)
    result = outcome.result() if outcome else None
    return dict(players=names, seed=seed, result=result, plies=len(board.history), moves=board.history,
                opening=list(opening), seat_plies=seat_plies,
                status="completed" if result else stop or "truncated", search_fallbacks=fallbacks)


def fit(output, *, settings=None, smoke=False, observe=None):
    import cma

    cfg = options(smoke) | (settings or {})
    check(cfg)
    if cfg["objective"] == "historical" and (settings or {}).get("depth") is None and not smoke:
        cfg["depth"] = 3
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=False)
    write(destination / "protocol.json", dict(source=SOURCE, smoke=smoke, **cfg))
    adapter = DragonAdapter(cfg["board"])
    search = cfg | {"baseline_modules": {name: baseline_module(name) for name in ("Jackman", "Gygax")}}
    historical = cfg["objective"] == "historical"
    x0 = [0.] * 25 if historical else PRE
    optimizer = cma.CMAEvolutionStrategy(x0, 1., {
        "maxiter": cfg["iterations"], "popsize": cfg["population"], "seed": cfg["seed"],
        "verbose": -9, "verb_disp": 0, "verb_log": 0,
    })
    history = []
    environment_steps = 0
    with material_variant(adapter.evaluator, not historical):
        if observe is not None:
            observe(adapter, search, 0, environment_steps, list(x0))
        while not optimizer.stop():
            candidates = optimizer.ask()
            fitnesses, collection = [], []
            for index, vector in enumerate(candidates):
                scores, games = [], []
                opponents = ("Random 1",) if historical else ("Jackman", "Gygax", "Random 1")
                for number, opponent in enumerate(opponents):
                    for pair in range(3 if historical else cfg["pairs"]):
                        seed = cfg["seed"] + len(history) * 10000 + number * 101 + pair
                        for seat in (0,) if historical else (0, 1):
                            names = ("Dragonfish evolved", opponent)[::1 if seat == 0 else -1]
                            vectors = (vector, None)[::1 if seat == 0 else -1]
                            game = match(adapter, names, vectors, search, seed, seconds=cfg["train_seconds"])
                            games.append(game)
                            environment_steps += game["plies"]
                            win = game["result"] == ("1-0" if seat == 0 else "0-1")
                            if game["status"] == "completed":
                                score = (1. + 300. / game["plies"] if historical else 1.) if win else (
                                    .5 if historical and game["result"] == "1/2-1/2" else 0.)
                                scores.append(score)
                row = dict(candidate=index, samples=len(scores), games=games)
                collection.append(row)
                if len(scores) != len(games):
                    write(destination / "incomplete_generation.json", dict(
                        completed_generations=len(history), candidates=collection,
                        reason="Each candidate must have the same number of adjudicated games"))
                    raise RuntimeError("Dragonchess game did not terminate; raise max_plies or inspect the log")
                fitnesses.append(-sum(scores) / len(scores))
            optimizer.tell(candidates, fitnesses)
            history.append(dict(iteration=len(history) + 1, best=-min(fitnesses), candidates=collection,
                                fitness=[-value for value in fitnesses], training_environment_steps=environment_steps))
            write(destination / "training.json", history)
            if observe is not None:
                observe(adapter, search, len(history), environment_steps, list(map(float, optimizer.result.xbest)))
    vector = list(map(float, optimizer.result.xbest))
    checkpoint = dict(schema="dragonfish_cmaes_v1", source=SOURCE, settings=cfg,
                      generations=len(history), best=float(-optimizer.result.fbest), vector=vector,
                      training_environment_steps=environment_steps)
    write(destination / "dragonfish.json", checkpoint)
    return checkpoint


def check(cfg):
    for name in ("iterations", "population", "pairs", "rounds", "depth", "max_plies", "seed"):
        if type(cfg[name]) is not int or cfg[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    if cfg["population"] < 2 or cfg["objective"] not in {"paper", "historical"}:
        raise ValueError("Unknown objective or insufficient population")
    if any(not isfinite(cfg[key]) or cfg[key] <= 0 for key in ("seconds", "train_seconds")):
        raise ValueError("Both move budgets must be positive and finite")


def swiss(checkpoint, output, *, overrides=None):
    data = json.loads(Path(checkpoint).read_text(encoding="utf-8"))
    if data.get("schema") != "dragonfish_cmaes_v1" or len(data["vector"]) != 25:
        raise ValueError("Use a checkpoint generated by the 25-factor CMA-ES runner")
    cfg = data["settings"] | (overrides or {})
    if cfg["objective"] != data["settings"]["objective"]:
        raise ValueError("The Swiss and CMA-ES evaluator variants must agree")
    check(cfg)
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=False)
    adapter = DragonAdapter(cfg["board"])
    search = cfg | {"baseline_modules": {name: baseline_module(name) for name in ("Jackman", "Gygax")}}
    rows = [dict(agent=name, score=0., wins=0, draws=0, losses=0, incomplete=0, elo=1500.)
            for name in PARTICIPANTS]
    report = dict(settings=cfg, checkpoint=str(Path(checkpoint).resolve()), standings=rows, games=[])
    vectors = {"Dragonfish evolved": data["vector"], "Dragonfish pre": PRE}
    with material_variant(adapter.evaluator, cfg["objective"] == "paper"):
        for index in range(cfg["rounds"]):
            rows.sort(key=lambda row: (-row["score"], -row["elo"]))
            for left, right in zip(rows[::2], rows[1::2], strict=True):
                names = (left["agent"], right["agent"])
                seed = cfg["seed"] + index * 100 + len(report["games"]) % 4
                game = match(adapter, names, tuple(vectors.get(name) for name in names), search,
                             seed, seconds=cfg["seconds"])
                report["games"].append(dict(round=index + 1, **game))
                if game["status"] != "completed":
                    left["incomplete"] += 1
                    right["incomplete"] += 1
                    continue
                result = {"1-0": 1., "0-1": 0., "1/2-1/2": .5}[game["result"]]
                expected = 1. / (1. + 10. ** ((right["elo"] - left["elo"]) / 400.))
                left["elo"] += 32 * (result - expected)
                right["elo"] += 32 * ((1. - result) - (1. - expected))
                for row, score in ((left, result), (right, 1. - result)):
                    row["score"] += score
                    row[{1.: "wins", .5: "draws", 0.: "losses"}[score]] += 1
            write(destination / "swiss.json", report)
    rows.sort(key=lambda row: (-row["score"], -row["elo"]))
    write(destination / "swiss.json", report)
    return report
