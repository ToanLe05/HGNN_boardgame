"""Fit Ludii-style regressors from the project's paired fixed-opponent evidence."""

from collections import Counter, defaultdict
from contextlib import ExitStack, closing, contextmanager
from copy import deepcopy
from hashlib import sha256
import importlib
from itertools import combinations
import json
from math import isfinite
from pathlib import Path
import random
import sqlite3
import sys


FIXED = Path(__file__).resolve().parents[2] / "FixedOpponents"
POOL = ("Ludii Alpha-Beta", "Ludii MC-GRAVE", "Ludii Biased MCTS")
MODES = ("portfolio", "ensemble", "weighted")
HEURISTICS = ("MaterialPos", "MobilitySimplePos", "CentreProximityPos")
DEFAULT_RUN = FIXED / "runs" / "round_robin_20261124"
SCHEMA = "project_ludii_hyper_agents_v1"


@contextmanager
def referee(work):
    sys.path.insert(0, str(FIXED))
    try:
        arena = importlib.import_module("arena")
        ludii = importlib.import_module("ludii_adapter")
        from hgnn_boardgame.java_runtime import ensure_jvm

        ensure_jvm(ludii.JAR, work)
        yield arena, ludii
    finally:
        sys.path.remove(str(FIXED))


def evidence(run=DEFAULT_RUN, min_pairs=1):
    """Each eligible track has reversed-seat completed pairs for all three agents."""
    if type(min_pairs) is not int or min_pairs < 1:
        raise ValueError("min_pairs must be positive")
    run = Path(run)
    database = run / "games.sqlite3"
    wal = database.with_name(database.name + "-wal")
    if wal.exists() and wal.stat().st_size:
        raise ValueError("Use the finished tournament DB after SQLite checkpoints its WAL")
    protocol = json.loads((run / "protocol.json").read_text(encoding="utf-8"))
    recorded = protocol["tracks"]
    pairs = defaultdict(dict)
    uri = database.resolve().as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        query = "SELECT game,seed,first_id,second_id,data FROM bouts WHERE state='done'"
        for game, seed, first, second, data in connection.execute(query):
            if first not in POOL or second not in POOL:
                continue
            row = json.loads(data)
            if row["status"] == "completed" and row["result"] in ("1-0", "0-1", "1/2-1/2"):
                if (row["first"], row["second"]) != (first, second):
                    raise ValueError("Tournament record does not match its stored schedule")
                pairs[game, tuple(sorted((first, second))), seed][first] = row["result"]
    scores = defaultdict(list)
    for (track, pair, _seed), outcomes in pairs.items():
        if set(outcomes) == set(pair):
            for agent in pair:
                other = next(opponent for opponent in pair if opponent != agent)
                scores[track, agent, other].append(int(outcomes[agent] == "1-0") + int(outcomes[other] == "0-1"))
    eligible = {}
    for track, profile in recorded.items():
        specs = {spec["id"]: spec for spec in profile["opponents"] if spec["adapter"] == "ludii"}
        if not set(POOL) <= specs.keys():
            continue
        counts = {"/".join(pair): len(scores[track, *pair]) for pair in combinations(POOL, 2)}
        if not all(count >= min_pairs for count in counts.values()):
            continue
        rates = {
            agent: sum(sum(scores[track, agent, b]) / (2 * len(scores[track, agent, b]))
                       for b in POOL if b != agent) / (len(POOL) - 1)
            for agent in POOL
        }
        eligible[track] = dict(profile=profile, paired_openings=counts, target=rates)
    return eligible, protocol


def game_features(track, profile, ludii):
    """Same categories as the paper, compiled on the project's mapped Ludii game."""
    from jpype import JClass

    board = profile["board"] if "board" in profile else {}
    game = ludii.oracle_for(track.split(":")[0], board.get("size"), board.get("variant")).game
    concepts = JClass("other.concept.Concept").values()
    booleans = game.booleanConcepts()
    numeric = {int(entry.getKey()): entry.getValue() for entry in game.nonBooleanConcepts().entrySet()}
    features = {}
    for concept in concepts:
        if str(concept.computationType().name()) != "Compilation":
            continue
        kind = str(concept.dataType().name())
        if kind == "BooleanData":
            value = float(bool(booleans.get(concept.id())))
        elif kind in ("DoubleData", "IntegerData"):
            value = float(str(numeric.get(int(concept.id()), 0.)))
        else:
            continue
        if not isfinite(value):
            raise ValueError("Non-finite Ludii concept")
        features[str(concept.name())] = value
    info = JClass("ludemeplexDetection.GetLudemeInfo").getLudemeInfo()
    ludemes = game.description().callTree().analysisFormat(0, info)
    for row in ludemes.entrySet():
        if int(row.getValue()) > 0:
            features[str(row.getKey().symbol().path())] = 1.
    return features


def replace_heuristic(spec, heuristic):
    return dict(spec, heuristic=heuristic) if heuristic and spec["agent"] == "Alpha-Beta" else spec


def create_expert(ludii, game, spec, profile):
    if "heuristic" not in spec:
        return ludii.Ludii(game, spec, profile)

    class AlphaBeta(ludii.Ludii):
        def start(self, seat):
            from jpype import JClass

            super().start(seat)
            heuristics = JClass("utils.AIUtils").convertStringtoHeuristic(spec["heuristic"])
            if heuristics is None:
                raise ValueError(f"Ludii did not resolve {spec['heuristic']!r}")
            self.ai.closeAI()
            self.ai = JClass("search.minimax.AlphaBetaSearch")(heuristics)
            self.ai.initAI(self.game, seat)

    return AlphaBeta(game, spec, profile)


def collect_heuristics(arena, ludii, track, profile, pairs, seed):
    game = track.split(":")[0]
    spec = {s["id"]: s for s in profile["opponents"]}
    alpha, reference = spec[POOL[0]], spec[POOL[1]]
    grouped = defaultdict(list)

    def factory(game, spec, config, _seed):
        return create_expert(ludii, game, spec, config)

    for index in range(pairs):
        start = seed + index
        opening = arena.opening_for(game, profile, start)
        for heuristic in HEURISTICS:
            selected = replace_heuristic(dict(alpha, id=heuristic), heuristic)
            for order in ((selected, reference), (reference, selected)):
                row = arena.play(game, profile, *order, opening, start, opponent_factory=factory)
                grouped[heuristic].append(row)
    scores = {}
    for heuristic, rows in grouped.items():
        verified = [row for left, right in zip(rows[::2], rows[1::2], strict=True)
                    if left["status"] == right["status"] == "completed" for row in (left, right)]
        if verified:
            scores[heuristic] = sum(row["winner"] == heuristic for row in verified) / len(verified)
    return scores, dict(grouped)


def fit(output, *, held_out, training_tracks=None, run=DEFAULT_RUN, min_pairs=1,
        trees=150, heuristic_pairs=0, seed=69):
    from joblib import dump
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.multioutput import MultiOutputRegressor

    artifact = Path(output)
    tracks, protocol = evidence(run, min_pairs)
    held_out = list(held_out)
    excluded_games = {track.split(":")[0] for track in held_out}
    selected = list(training_tracks) if training_tracks is not None else [
        track for track in tracks if track.split(":")[0] not in excluded_games]
    if not held_out or not set(held_out) <= tracks.keys():
        raise ValueError(f"Choose held-out tracks from {list(tracks)}")
    if len(selected) < 2 or len(set(selected)) != len(selected) or not set(selected) <= tracks.keys():
        raise ValueError(f"Select at least two unique eligible training tracks from {list(tracks)}")
    if any(track.split(":")[0] in excluded_games for track in selected):
        raise ValueError("A held-out game cannot appear in training under another rules variant")
    if type(heuristic_pairs) is not int or heuristic_pairs < 0 or type(trees) is not int or trees < 1:
        raise ValueError("Invalid forest or heuristic budget")
    artifact.mkdir(parents=True, exist_ok=False)
    heuristic_rows, heuristic_matches = {}, {}
    with referee(artifact / "java") as (arena, ludii):
        features = {}
        for track in selected:
            profile = tracks[track]["profile"]
            features[track] = game_features(track, profile, ludii)
            if heuristic_pairs:
                scores, games = collect_heuristics(arena, ludii, track, profile, heuristic_pairs, seed)
                heuristic_matches[track] = games
                if set(scores) == set(HEURISTICS):
                    heuristic_rows[track] = scores
        feature_names = sorted({key for row in features.values() for key in row})
        matrices = {track: [row.get(c, 0.) for c in feature_names] for track, row in features.items()}
        factory = RandomForestRegressor(n_estimators=trees, random_state=seed)
        agent_model = MultiOutputRegressor(factory)
        agent_model.fit([matrices[track] for track in selected],
                        [[tracks[track]["target"][a] for a in POOL] for track in selected])
        heuristic_model = None
        if heuristic_pairs:
            (artifact / "heuristic_matches.json").write_text(
                json.dumps(heuristic_matches, indent=2) + "\n", encoding="utf-8")
            if len(heuristic_rows) < 2:
                raise RuntimeError("Fewer than two fully labelled heuristic tracks; inspect heuristic_matches.json")
            heuristic_model = MultiOutputRegressor(factory)
            heuristic_model.fit([matrices[t] for t in heuristic_rows],
                                [[r[h] for h in HEURISTICS] for r in heuristic_rows.values()])
        ludii_hash = sha256(ludii.JAR.read_bytes()).hexdigest()
    metadata = dict(schema=SCHEMA, training_tracks=selected, held_out=held_out, features=feature_names,
                    roster_sha256=protocol["roster_sha256"], ludii_sha256=ludii_hash,
                    pool=list(POOL), heuristic_pool=list(HEURISTICS) if heuristic_model else [],
                    heuristic_tracks=list(heuristic_rows), trees=trees, seed=seed, min_pairs=min_pairs,
                    dataset=str(Path(run).resolve()),
                    evidence={t: dict(pairs=tracks[t]["paired_openings"], labels=tracks[t]["target"]) for t in selected})
    dump(dict(agents=agent_model, heuristics=heuristic_model), artifact / "forests.joblib")
    (artifact / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                                            encoding="utf-8")
    return metadata


class HyperAgent:
    def __init__(self, components, predictions, mode, seed):
        self.components = components
        self.predictions = predictions
        self.mode = mode
        self.rng = random.Random(seed)
        self.players = None

    def start(self, seat):
        with ExitStack() as stack:
            for name, player in self.components:
                stack.callback(player.close)
                player.start(seat)
            self.players = stack.pop_all()

    def select(self, board, history, legal):
        votes = defaultdict(float)
        for name, player in self.components:
            move = player.select(board, history, legal)
            votes[move] += self.predictions[name] if self.mode == "weighted" else 1.
        top = max(votes.values())
        return self.rng.choice(sorted(move for move, weight in votes.items() if weight == top))

    def close(self):
        if self.players is not None:
            self.players.close()
            self.players = None


def evaluate(artifact, track, *, output, modes=MODES, pairs=1, seed=2718, budget=None, win_scores=None):
    from joblib import load

    artifact, output = Path(artifact), Path(output)
    metadata = json.loads((artifact / "metadata.json").read_text(encoding="utf-8"))
    if metadata["schema"] != SCHEMA or track not in metadata["held_out"]:
        raise ValueError("Choose a held-out track from this checkpoint")
    if type(pairs) is not int or pairs < 1 or not modes or any(mode not in MODES for mode in modes):
        raise ValueError("Choose valid voting modes and a positive paired budget")
    tracks, protocol = evidence(metadata["dataset"], metadata["min_pairs"])
    if protocol["roster_sha256"] != metadata["roster_sha256"]:
        raise ValueError("Tournament roster does not match the training artifact")
    profile = deepcopy(tracks[track]["profile"])
    game = track.split(":")[0]
    output.mkdir(parents=True, exist_ok=False)
    with referee(output / "java") as (arena, ludii):
        if sha256(ludii.JAR.read_bytes()).hexdigest() != metadata["ludii_sha256"]:
            raise ValueError("Ludii feature extractor has changed")
        # Load only a locally generated training artifact.
        models = load(artifact / "forests.joblib")
        values = game_features(track, profile, ludii)
        x = [[values.get(c, 0.) for c in metadata["features"]]]
        prediction = models["agents"].predict(x)[0]
        scores = {a: float(p) for a, p in zip(POOL, prediction, strict=True)}
        options = models["heuristics"].predict(x)[0] if models["heuristics"] is not None else None
        heuristic = HEURISTICS[int(options.argmax())] if options is not None else None
        specs = {s["id"]: s for s in profile["opponents"] if s["id"] in POOL}
        if budget is not None:
            for spec in specs.values():
                spec["budget"].update(budget)
        report = dict(track=track, predictions=scores, heuristic=heuristic, budget=budget, games=[], summary={})

        def factory(game, spec, config, match_seed):
            if spec["adapter"] != "hyper":
                # Keep the same Alpha-Beta heuristic when comparing its standalone agent.
                return create_expert(ludii, game, replace_heuristic(spec, heuristic), config)
            mode = spec["mode"]
            chosen = (max(POOL, key=scores.__getitem__),) if mode == "portfolio" else POOL
            members = []
            for name in chosen:
                member = deepcopy(replace_heuristic(specs[name], heuristic))
                limits = member["budget"]
                if len(chosen) > 1 and limits["seconds"] > 0:
                    limits["seconds"] /= len(chosen)
                if len(chosen) > 1 and limits["iterations"] > 0:
                    limits["iterations"] = max(1, limits["iterations"] // len(chosen))
                members.append((name, create_expert(ludii, game, member, config)))
            return HyperAgent(members, scores, mode, match_seed)

        reference = specs[POOL[1]]
        panel = win_scores.native_panel(game, profile.get("board", {})) if win_scores and win_scores.enabled else None
        for mode in modes:
            row_stats = Counter()
            challenger = dict(id=mode, mode=mode, adapter="hyper")
            if panel is not None:
                win_scores.native_point(panel, f"{track}-{mode}", lambda agent_seed: factory(
                    game, challenger, profile, agent_seed), progress=0, steps=None,
                    checkpoint=artifact, inference={"mode": mode, "component_budgets": budget})
            for index in range(pairs):
                opening = arena.opening_for(game, profile, seed + index)
                for order in ((challenger, reference), (reference, challenger)):
                    row = arena.play(game, profile, *order, opening, seed + index, opponent_factory=factory)
                    report["games"].append(dict(mode=mode, **row))
                    if row["status"] == "completed":
                        row_stats["wins" if row["winner"] == mode else "draws" if row["winner"] is None else "losses"] += 1
                    else:
                        row_stats[row["status"]] += 1
                report["summary"][mode] = dict(row_stats)
                (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            if win_scores is not None:
                games = [dict(row, candidate_seat=1 if row["first"] == mode else 2, opponent=reference["id"])
                         for row in report["games"] if row["mode"] == mode]
                win_scores.from_games(f"{track}-{mode}-paper-reference", game, profile.get("board", {}),
                                      games=games, progress=0, steps=None, checkpoint=artifact,
                                      protocol={"source": "existing held-out native matches", "mode": mode,
                                                "opponent": reference, "component_budgets": budget})
    return report
