"""Paired cross-play with the existing project environments as referee."""

import argparse
from collections import Counter
from contextlib import ExitStack
from importlib import import_module
from itertools import combinations
import json
from pathlib import Path
import random
import sys
import time

HOME = Path(__file__).resolve().parent
PROJECT = HOME.parents[1]
sys.path.insert(0, str(PROJECT))

if __package__:
    from .opponents import build_opponent
else:
    from opponents import build_opponent


def make_environment(game, board_options):
    rules = import_module(f"{game}.rules")
    environment = import_module(f"{game}.environment")
    if game == "Chess":
        import chess

        board = chess.Board(**board_options)
    else:
        board = rules.Board(**board_options)
    return getattr(environment, f"{game}Environment")(board)


def legal_moves(game, board):
    if game == "Chess":
        return tuple(move.uci() for move in board.legal_moves)
    return tuple(board.legal_moves)


def step(game, env, move):
    if game == "Chess":
        import chess

        move = chess.Move.from_uci(move)
    if game == "Othello":
        return env.step(move)[1]
    return env.step(move, return_observation=False)[1]


def opening_for(game, config, seed):
    rng = random.Random(seed)
    env = make_environment(game, config.get("board", {}))
    moves = []
    for _ in range(config.get("opening_plies", 2)):
        move = rng.choice(sorted(legal_moves(game, env.board)))
        moves.append(move)
        if step(game, env, move) is not None:
            raise ValueError("Opening is already terminal")
    return moves


def play(game, config, first, second, opening, seed, *, opponent_factory=build_opponent):
    env = make_environment(game, config.get("board", {}))
    start = time.perf_counter()
    used = [0.0, 0.0]
    seat_plies = [0, 0]
    history = list(opening)
    direct_go_validation = game == "Go" and first["adapter"] == second["adapter"] == "gtp"
    record = dict(first=first["id"], second=second["id"], seed=seed, opening=opening,
                  moves=history, result=None, winner=None)
    for move in opening:
        step(game, env, move)
    seat = 0
    try:
        with ExitStack() as stack:
            players = []
            for seat, spec in enumerate((first, second)):
                agent = opponent_factory(game, spec, config, seed)
                stack.callback(agent.close)
                agent.start(seat + 1)
                players.append(agent)

            while len(history) < config["max_plies"]:
                seat = 0 if env.board.turn else 1
                legal = None if direct_go_validation else legal_moves(game, env.board)
                if legal == ():
                    raise RuntimeError("Referee returned no legal actions for a live game")
                before = time.perf_counter()
                move = players[seat].select(env.board, history, legal)
                used[seat] += time.perf_counter() - before
                if legal is not None and move not in legal:
                    record.update(status="illegal_move", attempted_move=move, fault_seat=seat + 1)
                    break
                try:
                    outcome = step(game, env, move)
                except ValueError:
                    if not direct_go_validation:
                        raise
                    record.update(status="illegal_move", attempted_move=move, fault_seat=seat + 1)
                    break
                history.append(move)
                seat_plies[seat] += 1
                if outcome is not None:
                    winner = None if outcome.winner is None else (first if outcome.winner else second)["id"]
                    termination = getattr(outcome, "termination", "normal")
                    record.update(status="completed", result=outcome.result(), winner=winner,
                                  termination=str(getattr(termination, "name", termination)))
                    break
            else:
                record["status"] = "truncated"
    except Exception as exc:
        record.update(status="error", fault_seat=seat + 1, error_type=type(exc).__name__, error=str(exc))
    record.update(plies=len(history), seat_plies=seat_plies, seconds=round(time.perf_counter() - start, 4),
                  select_seconds=[round(seconds, 4) for seconds in used])
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game")
    parser.add_argument("--roster", type=Path, default=HOME / "roster.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--opening-pairs", type=int, default=1)
    parser.add_argument("--opponents", nargs="+", help="Run only the specified opponent IDs")
    args = parser.parse_args()
    if args.opening_pairs < 1:
        parser.error("--opening-pairs must be at least 1")
    configs = json.loads(args.roster.read_text(encoding="utf-8"))
    if args.game not in configs:
        parser.error(f"Unknown game {args.game!r}")
    config = configs[args.game]
    opponents = config["opponents"]
    if args.opponents:
        index = {spec["id"]: spec for spec in opponents}
        if len(set(args.opponents)) < 2 or set(args.opponents) - index.keys():
            parser.error("Select at least two distinct IDs from the roster")
        opponents = [index[name] for name in dict.fromkeys(args.opponents)]
    seeds = range(args.seed, args.seed + args.opening_pairs)
    openings = {seed: opening_for(args.game.split(":")[0], config, seed) for seed in seeds}
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = dict(game=args.game, config=config, schedule=[spec["id"] for spec in opponents],
                    opening_pairs=args.opening_pairs, openings=openings)
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    games = []
    with (args.output / "games.jsonl").open("x", encoding="utf-8") as log:
        for first, second in combinations(opponents, 2):
            for seed, opening in openings.items():
                for player_one, player_two in ((first, second), (second, first)):
                    result = play(args.game.split(":")[0], config, player_one, player_two, opening, seed)
                    log.write(json.dumps(result) + "\n")
                    log.flush()
                    games.append(result)
                    print(result["first"], result["second"], result["status"],
                          result["result"], result["plies"], result.get("error", ""), flush=True)
    summary = dict(game=args.game, statuses=Counter(row["status"] for row in games), opponents={})
    for spec in opponents:
        name = spec["id"]
        scheduled = [row for row in games if name in (row["first"], row["second"])]
        completed = [row for row in scheduled if row["status"] == "completed"]
        wins = sum(row["winner"] == name for row in completed)
        draws = sum(row["winner"] is None for row in completed)
        summary["opponents"][name] = dict(scheduled=len(scheduled), completed=len(completed),
                                          wins=wins, draws=draws, losses=len(completed) - wins - draws)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
