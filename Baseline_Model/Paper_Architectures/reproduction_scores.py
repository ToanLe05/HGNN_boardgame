"""Win-score observations for paper runners, keyed by game, rules and training phase."""

from collections import Counter
from contextlib import contextmanager
import csv
import json
from pathlib import Path
import random
from uuid import uuid4


FIXED = {"Hex": "Ludii MC-GRAVE", "GameOfY": "Ludii MC-GRAVE",
         "Xiangqi": "Pikafish 2026-09-06", "Othello": "Ludii MC-GRAVE"}


PANEL_DEFAULTS = {
    "games_per_opponent":100, "opening_plies":2, "opening_seed_offset":1_000_003,
    "temperature":0., "controls":["Random", "UCT"], "uct_rollouts":64, "uct_exploration":1.4142135623730951,
    "uct_depth":128, "confidence":.95, "bootstrap_repetitions":2000, "threshold":.5,
    "fixed_overrides":{}, "extra_opponents":{},
}

def normalized_auc(axis, scores, stop=None, *, start=None):
    """Integrate measured scores over the action interval, clipping by interpolation."""
    if len(axis) != len(scores) or len(axis) < 2 or any(x is None for x in axis):
        return None
    begin = axis[0] if start is None else start
    end = axis[-1] if stop is None else stop
    if not axis[0] <= begin < end <= axis[-1] or any(b <= a for a, b in zip(axis, axis[1:])):
        return None
    area = 0.
    for a, b, x, y in zip(axis, axis[1:], scores, scores[1:]):
        left, right = max(a, begin), min(b, end)
        if left >= right:
            continue
        if x is None or y is None:
            return None
        first = x + (y - x) * ((left - a) / (b - a))
        last = x + (y - x) * ((right - a) / (b - a))
        area += (right - left) * (first + last) * .5
    return area / (end - begin)


def milestones(total):
    return {0} if total == 0 else {0, total, *(max(1, total * i // 4) for i in (1, 2, 3))}


class Player:
    """Stateless adapter for a selector expressed in native move names."""

    def __init__(self, select):
        self.select = select

    def start(self, _seat):
        pass

    def close(self):
        pass


@contextmanager
def preserve_python_rng():
    state = random.getstate()
    try:
        yield
    finally:
        random.setstate(state)


def game_summary(rows, seed, *, bootstrap=0):
    from hgnn_boardgame.metrics import match_summary

    matches = []
    for row in rows:
        reward = None
        if row["status"] == "completed":
            candidate = row["first"] if row["candidate_seat"] == 1 else row["second"]
            reward = 0 if row["winner"] is None else 1 if row["winner"] == candidate else -1
        matches.append(dict(reward=reward, seat=row["candidate_seat"] == 1,
                            opponent=row["opponent"], opening=json.dumps([row.get("seed"), row.get("opening")]),
                            environment_steps=row["plies"] - len(row.get("opening") or ())))
    summary = match_summary(matches, bootstrap_repetitions=bootstrap, seed=seed)
    states = Counter(row["status"] for row in rows)
    seat_counts = [row.get("seat_plies") for row in rows]
    summary.update(errors=states["error"], illegal_moves=states["illegal_move"],
                   truncated=states["truncated"], evaluation_steps=sum(m["environment_steps"] for m in matches),
                   evaluation_candidate_moves=(
                       sum(plies[row["candidate_seat"] - 1]
                           for row, plies in zip(rows, seat_counts, strict=True))
                       if rows and all(plies is not None for plies in seat_counts) else None))
    return summary


class WinScores:
    def __init__(self, run):
        self.run = run
        self.enabled = run.args.win_score
        self.series = {}
        self.notes = []
        self.count = 0
        self.identity = {key: run.data[key] for key in ("model", "environment_mode", "preset", "seed")}

    def note(self, reason):
        if reason not in self.notes:
            self.notes.append(reason)

    def record(self, series, game, board, *, progress, steps, checkpoint, protocol,
               opponents, games=(), training=None, flush=True):
        if steps is not None and (type(steps) is not int or steps < 0):
            raise ValueError("Training action counts must be measured nonnegative integers")
        identity = dict(game=game, board=board, protocol=protocol)
        line = self.series.setdefault(series, {**identity, "checkpoints": []})
        if any(line[key] != value for key, value in identity.items()):
            raise ValueError(f"The evaluation protocol changed within {series}")
        points = line["checkpoints"]
        if points and progress <= points[-1]["progress"]:
            raise ValueError(f"Checkpoint order is not increasing in {series}")
        if points and steps is not None and points[-1]["training"]["environment_steps"] is not None:
            if steps < points[-1]["training"]["environment_steps"]:
                raise ValueError(f"Training actions decreased in {series}")
        point = dict(progress=progress, checkpoint=str(checkpoint) if checkpoint is not None else None,
                     training={**(training or {}), "environment_steps": steps}, opponents=opponents)
        if games:
            from .reproduction_cli import write_json

            directory = self.run.output / "win_score_games"
            directory.mkdir(exist_ok=True)
            self.count += 1
            path = directory / f"{self.count:05d}.json"
            write_json(path, games)
            point["games"] = path.relative_to(self.run.output).as_posix()
        points.append(point)
        if flush:
            self.save("running")

    def from_games(self, series, game, board, *, games, progress, steps, checkpoint, protocol, training=None):
        ids = dict.fromkeys(row["opponent"] for row in games)
        if ids:
            self.record(series, game, board, progress=progress, steps=steps, checkpoint=checkpoint,
                        protocol=protocol, games=games, training=training,
                        opponents={opponent: game_summary([row for row in games if row["opponent"] == opponent],
                                                          self.run.args.seed) for opponent in ids})

    def native_panel(self, game, board):
        from Experiments.adapters import Adapter
        from Experiments.selfplay_esp import fixed_spec
        from .reproduction_panel import Evaluator

        track, selected, profile = fixed_spec(game, board, FIXED.get(game))
        available = {opponent["id"]: opponent for opponent in profile["opponents"]}
        available.update(Random=dict(id="Random", adapter="random"), UCT=dict(id="UCT", adapter="uct"))
        names = self.run.args.score_opponent or ["Random", "UCT", selected["id"]]
        missing = [name for name in names if name not in available]
        if missing:
            raise ValueError(f"{track} does not provide fixed opponent(s): {', '.join(missing)}")
        defaults = dict(uct_rollouts=4, bootstrap_repetitions=0) if self.run.smoke else {}
        games = self.run.args.score_games or (2 if self.run.smoke else PANEL_DEFAULTS["games_per_opponent"])
        options = {**PANEL_DEFAULTS, **defaults, "games_per_opponent": games}
        limit = self.run.args.score_max_plies or profile["max_plies"]
        domain = {"max_plies": limit}
        return Evaluator({"fixed": selected["id"]}, domain, Adapter(game, board),
                         self.run.args.seed, options, opponents=[available[name] for name in names])

    def native_point(self, panel, series, factory, *, progress, steps, checkpoint, training=None,
                     inference=None):
        protocol = {**panel.describe(), "source": "paired fixed-opponent evaluation",
                    "rules": "project arena", "candidate_inference": inference}
        protocol["openings"] = {str(key): value for key, value in protocol["openings"].items()}
        summaries, games = panel.score_player(factory)
        self.record(series, panel.game.game, panel.game.board_kwargs, progress=progress, steps=steps,
                    checkpoint=checkpoint, protocol=protocol, opponents=summaries, games=games, training=training)

    def save(self, run_status):
        from .reproduction_cli import write_json

        curves = {}
        for series, line in self.series.items():
            points = line["checkpoints"]
            axis = [point["training"]["environment_steps"] for point in points]
            names = dict.fromkeys(name for point in points for name in point["opponents"])
            curves[series] = {}
            for name in names:
                values = [point["opponents"].get(name, {}).get("score") for point in points]
                curves[series][name] = dict(
                    nAUC_actions=normalized_auc(axis, values),
                    first_action=axis[0], last_action=axis[-1],
                    zero_shot=values[0] if axis[0] == 0 else None, final=values[-1],
                    checkpoints=len(points), complete=all(value is not None for value in values))
        has_curve = any(row["nAUC_actions"] is not None for line in curves.values() for row in line.values())
        scored = any(point.get("score") is not None for line in self.series.values()
                     for row in line["checkpoints"] for point in row["opponents"].values())
        status = "curve" if has_curve else "score_only" if scored else "incomplete" if self.series else "unavailable"
        write_json(self.run.output / "win_score.json", {
            "schema_version": 1, **self.identity, "run_status": run_status, "status": status,
            "action_unit": "one real training environment move, excluding search and evaluation",
            "score_unit": "(wins + 0.5 * draws) / completed. Measured incomplete schedules have null scores.",
            "series": self.series, "curves": curves, "notes": self.notes,
        })
        meta = [*self.identity, "series", "game", "board", "opponent", "progress", "environment_steps", "checkpoint"]
        measures = ("score", "completed_score", "wins", "draws", "losses", "scheduled", "completed",
                    "truncated", "errors", "illegal_moves", "evaluation_steps", "evaluation_candidate_moves",
                    "nAUC_actions")
        target = self.run.output / "win_score.csv"
        temporary = target.with_name(f".{target.name}.{uuid4().hex}.tmp")
        try:
            with temporary.open("x", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=meta + list(measures))
                writer.writeheader()
                for series, line in self.series.items():
                    board = json.dumps(line["board"], sort_keys=True, ensure_ascii=False)
                    for point in line["checkpoints"]:
                        for name, summary in point["opponents"].items():
                            writer.writerow({
                                **self.identity, "series": series, "game": line["game"], "board": board,
                                "opponent": name, "progress": point["progress"], "checkpoint": point["checkpoint"],
                                "environment_steps": point["training"]["environment_steps"],
                                **{key: summary.get(key) for key in measures if key != "nAUC_actions"},
                                "nAUC_actions": curves[series][name]["nAUC_actions"],
                            })
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
        self.run.data["win_score"] = {"status": status, "json": "win_score.json", "csv": "win_score.csv"}

    def finish(self, status):
        if not self.series and not self.notes:
            reason = self.run.data.get("reason")
            if reason:
                self.note(reason)
            elif not self.enabled:
                self.note("No comparable match observations in this stage. Use --win-score for a supported fixed panel.")
            else:
                self.note("This stage did not expose a playable checkpoint and a compatible fixed-opponent referee.")
        self.save(status)
