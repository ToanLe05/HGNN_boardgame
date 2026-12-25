"""Frozen opponents, exact two-seat schedules and native UCT."""

from copy import deepcopy
from dataclasses import dataclass, field
from math import inf, log, sqrt
import json
import random
import sys

import torch

from Baseline_Model.FixedOpponents import arena
from Experiments.selfplay_esp import BASELINES, fixed_spec
from hgnn_boardgame.metrics import match_summary
from hgnn_boardgame.replay_choice import pick_replay_action

CANDIDATE = "__study_candidate__"


@dataclass
class Node:
    board: object
    moves: list[str]
    children: dict = field(default_factory=dict)
    visits: int = 0
    first_return: float = 0.


class UCT:
    def __init__(self, adapter, seed, options):
        self.game = adapter
        self.random = random.Random(seed)
        self.rollouts = options["uct_rollouts"]
        self.depth = options["uct_depth"]
        self.c = options["uct_exploration"]
        self.steps = 0

    def start(self, _seat):
        pass

    def close(self):
        pass

    def push(self, board, move):
        self.game.push(board, move)
        self.steps += 1

    def select(self, board, _history, legal):
        root = Node(board, sorted(legal))
        for _ in range(self.rollouts):
            node, path, depth = root, [root], 0
            while not node.moves and node.children and depth < self.depth:
                sign = 1 if node.board.turn else -1

                def ucb(child):
                    return (sign * child.first_return / child.visits
                            + self.c * sqrt(log(max(node.visits, 1)) / child.visits)) if child.visits else inf

                node = max(node.children.values(), key=ucb)
                path.append(node)
                depth += 1
            if node.moves and depth < self.depth:
                move = node.moves.pop(self.random.randrange(len(node.moves)))
                nxt = node.board.copy()
                self.push(nxt, move)
                child = Node(nxt, sorted(self.game.legal_names(nxt)))
                node.children[move] = child
                node = child
                path.append(node)
                depth += 1
            simulated = node.board.copy()
            while depth < self.depth and (moves := self.game.legal_names(simulated)):
                self.push(simulated, self.random.choice(sorted(moves)))
                depth += 1
            reward = self.game.outcome(simulated)
            value = 0 if reward is None or reward.winner is None else 1 if reward.winner else -1
            for item in path:
                item.visits += 1
                item.first_return += value
        return max(root.children, key=lambda move: root.children[move].visits)


class Policy:
    def __init__(self, actor, adapter, seed, temperature):
        self.actor, self.game, self.temperature = actor, adapter, temperature
        self.rng = torch.Generator().manual_seed(seed)

    def start(self, _seat):
        pass

    def close(self):
        pass

    @torch.no_grad()
    def select(self, board, _history, legal):
        o = self.game.observe_board(board)
        if set(o["moves"]) != set(legal):
            raise ValueError("Policy and referee disagree on legal moves")
        logits, _ = self.actor.native_forward(o["state"], o["H"], o["candidates"])
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite policy score")
        move, _ = pick_replay_action(logits, o["moves"], self.temperature, self.rng)
        return move


class Evaluator:
    def __init__(self, route, domain, adapter, seed, options, *, opponents=None):
        self.game, self.options = adapter, options
        fixed = route["fixed"]
        overrides = options["fixed_overrides"].get(fixed, {})
        _, spec, original = fixed_spec(adapter.game, adapter.board_kwargs, fixed, overrides)
        self.profile = deepcopy(original)
        self.roster_board = deepcopy(self.profile.get("board", {}))
        self.profile.update(board=adapter.board_kwargs, max_plies=domain["max_plies"] + options["opening_plies"],
                            opening_plies=options["opening_plies"])
        extra = options["extra_opponents"].get(adapter.game, [])
        controls = [dict(id=name, adapter=name.lower()) for name in options["controls"]]
        self.opponents = [spec, *controls, *deepcopy(extra)] if opponents is None else deepcopy(opponents)
        ids = [opponent["id"] for opponent in self.opponents]
        if len(set(ids)) != len(ids) or CANDIDATE in ids:
            raise ValueError("Fixed opponents and controls must have unique IDs")
        opening_seed = seed + options["opening_seed_offset"]
        self.openings = {s: arena.opening_for(adapter.game, self.profile, s) for s in range(
            opening_seed, opening_seed + options["games_per_opponent"] // 2)}

    def describe(self):
        return dict(opponents=self.opponents, engine_selection_board=self.roster_board,
                    measured_board=self.game.board_kwargs, openings=self.openings,
                    temperature=self.options["temperature"], outcome_referee=self.game.game,
                    max_plies=self.profile["max_plies"],
                    uct={key: self.options[key] for key in ("uct_rollouts", "uct_depth", "uct_exploration")})

    def score(self, actor):
        actor.eval()
        return self.score_player(lambda seed: Policy(actor, self.game, seed, self.options["temperature"]))

    def score_player(self, candidate_factory):
        candidate = {"id": CANDIDATE, "adapter": "policy"}
        summaries, complete_games = {}, []
        sys.path.insert(0, str(BASELINES))
        try:
            for opponent in self.opponents:
                rows, raw = [], []
                for seed, history in self.openings.items():
                    for candidate_first in (True, False):
                        players = []

                        def factory(game, spec, profile, agent_seed):
                            if spec["id"] == CANDIDATE:
                                player = candidate_factory(agent_seed)
                            elif spec["adapter"] == "uct":
                                player = UCT(self.game, agent_seed, self.options)
                            else:
                                player = arena.build_opponent(game, spec, profile, agent_seed)
                            players.append(player)
                            return player

                        left, right = (candidate, opponent) if candidate_first else (opponent, candidate)
                        record = arena.play(self.game.game, self.profile, left, right, history, seed,
                                            opponent_factory=factory)
                        record["candidate_seat"] = 1 if candidate_first else 2
                        record["opponent"] = opponent["id"]
                        record["search_steps"] = sum(p.steps for p in players if isinstance(p, UCT))
                        reward = None
                        if record["status"] == "completed":
                            reward = 0 if record["winner"] is None else 1 if record["winner"] == CANDIDATE else -1
                        rows.append(dict(reward=reward, seat=candidate_first, opponent=opponent["id"],
                                         opening=json.dumps([seed, history]), environment_steps=record["plies"] - len(history)))
                        raw.append(record)
                summary = match_summary(rows, confidence=self.options["confidence"],
                                        bootstrap_repetitions=self.options["bootstrap_repetitions"],
                                        seed=next(iter(self.openings)))
                summary["errors"] = sum(row["status"] == "error" for row in raw)
                summary["illegal_moves"] = sum(row["status"] == "illegal_move" for row in raw)
                summary["truncated"] = sum(row["status"] == "truncated" for row in raw)
                summary["truncation_rate"] = summary["truncated"] / len(raw)
                summary["evaluation_steps"] = sum(row["environment_steps"] for row in rows)
                summary["evaluation_candidate_moves"] = sum(row["seat_plies"][row["candidate_seat"] - 1]
                                                            for row in raw)
                summary["evaluation_seconds"] = sum(row["seconds"] for row in raw)
                summary["uct_search_steps"] = sum(row["search_steps"] for row in raw)
                summaries[opponent["id"]] = summary
                complete_games.extend(raw)
        finally:
            sys.path.remove(str(BASELINES))
        return summaries, complete_games
