"""Block-independent action sampling, match play and decision accounting."""

from collections import Counter
from dataclasses import dataclass, field
from math import log, sqrt
from time import perf_counter

import torch

from .protocol import rng, stream_seed

ADAPTATION = ("uniform", "greedy")


class BudgetExhausted(Exception):
    pass


@dataclass
class Meter:
    limit: int | None = None
    counts: Counter = field(default_factory=Counter)
    phase: str = "play"
    boundary: object = None

    @property
    def spent(self):
        return self.counts["moves"] + self.counts["search_moves"]

    @property
    def remaining(self):
        return None if self.limit is None else self.limit - self.spent

    def before_decision(self):
        if self.remaining == 0:
            raise BudgetExhausted
        if self.boundary is not None:
            self.boundary(self.spent)

    def apply(self, position, move, *, simulated=False):
        self.before_decision()
        position.apply(move)
        self.counts["search_moves" if simulated else "moves"] += 1
        self.counts[f"{self.phase}.{'search_moves' if simulated else 'moves'}"] += 1


def result_for(position, cap, seat):
    if position.terminal:
        winner = position.winner
        return "D" if not winner else "W" if winner == seat else "L"
    return "C" if position.steps >= cap else None


def choose_index(logits, random, *, explore=False):
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite legal policy scores")
    if explore:
        return random.choices(range(len(logits)), weights=logits.softmax(0).tolist(), k=1)[0]
    indices = (logits == logits.max()).nonzero().flatten().tolist()
    return random.choice(indices)


def actor_move(actor, encoder, position, random, meter, *, explore=False):
    observation, decisions = encoder.encode(position)
    with torch.inference_mode():
        values = actor.score(observation)
    meter.counts["actor_forwards"] += 1
    return decisions[choose_index(values, random, explore=explore)].move


def greedy_index(encoder, obs, random):
    coords = encoder.geometry.coordinates

    def rank(candidate):
        center = -sum((value - .5) ** 2 for value in coords[candidate.target] if value is not None)
        return candidate.enemies_changed, candidate.promoted, center

    ranks = [rank(candidate) if candidate.target >= 0 else
             (candidate.enemies_changed, candidate.promoted, -float("inf")) for candidate in obs.candidates]
    best = max(ranks)
    return random.choice([i for i, value in enumerate(ranks) if value == best])


@dataclass
class TreeNode:
    position: object
    visits: int = 0
    total: float = 0.0
    moves: tuple = ()
    children: dict = field(default_factory=dict)
    priors: list | None = None


def search(position, random, meter, simulations, cap, evaluator=None, *, root_noise=False):
    """UCT with uniform rollouts, or neural PUCT with a leaf evaluator.

    Backpropagate a stable seat-1 value through swaps and consecutive moves.
    Every applied edge/rollout move passes through the same decision meter.
    """
    if simulations < 1:
        raise ValueError("Search requires at least one simulation")

    def expand(node):
        node.moves = node.position.raw_moves()
        if evaluator is None:
            return None
        priors, local_value = evaluator(node.position, node.moves)
        node.priors = priors
        return local_value if node.position.seat == 1 else -local_value

    root = TreeNode(position.copy())
    expand(root)
    if root_noise:
        noise = [random.gammavariate(.3, 1.) for _ in root.moves]
        total = sum(noise)
        root.priors = [.75 * prior + .25 * value / total for prior, value in zip(root.priors, noise)]

    for _ in range(simulations):
        path = [root]
        node = root
        while result_for(node.position, cap, 1) is None:
            sign = 1 if node.position.seat == 1 else -1
            unvisited = [i for i in range(len(node.moves)) if i not in node.children]
            if evaluator is None and unvisited:
                index = random.choice(unvisited)
            else:
                scores = []
                for i in range(len(node.moves)):
                    child = node.children.get(i)
                    n = child.visits if child else 0
                    q = sign * child.total / n if n else 0.
                    if evaluator is None:
                        bonus = sqrt(2 * log(node.visits) / n)
                    else:
                        bonus = 1.25 * node.priors[i] * sqrt(1 + node.visits) / (1 + n)
                    scores.append(q + bonus)
                best = max(scores)
                index = random.choice([i for i, score in enumerate(scores) if score == best])
            if index in node.children:
                # Traversal of a cached edge still queries a target transition
                # for the experiment's sample budget.
                meter.apply(node.position.copy(), node.moves[index], simulated=True)
                node = node.children[index]
                path.append(node)
                continue
            branch = node.position.copy()
            meter.apply(branch, node.moves[index], simulated=True)
            child = TreeNode(branch)
            node.children[index] = child
            node = child
            path.append(node)
            break

        status = result_for(node.position, cap, 1)
        if status is None and evaluator is not None:
            value = expand(node)
        else:
            if status is None:
                playout = node.position.copy()
                while status is None:
                    meter.apply(playout, random.choice(playout.raw_moves()), simulated=True)
                    status = result_for(playout, cap, 1)
            value = {"W": 1., "L": -1., "D": 0., "C": 0.}[status]
        if evaluator is None and result_for(node.position, cap, 1) is None and not node.moves:
            expand(node)
        for visited in path:
            visited.total += value
            visited.visits += 1
        meter.counts["search_rollouts"] += 1
        meter.counts["search_expanded_nodes"] += len(path) > 1 and node.visits == 1
    visits = [root.children[i].visits if i in root.children else 0 for i in range(len(root.moves))]
    return root.moves, visits


def opponent_move(name, encoder, position, random, meter, settings, archive=None):
    if name == "uniform":
        return random.choice(position.raw_moves())
    if name == "greedy":
        obs, decisions = encoder.encode(position)
        return decisions[greedy_index(encoder, obs, random)].move
    if name == "uct":
        moves, visits = search(position, random, meter, settings.search_rollouts, settings.max_moves)
        best = max(visits)
        return moves[random.choice([i for i, visits_i in enumerate(visits) if visits_i == best])]
    if name == "source_archive" and archive is not None:
        move = actor_move(archive, encoder, position, random, meter)
        meter.counts["archive_actor_forwards"] += 1
        return move
    raise ValueError(f"Opponent unavailable: {name}")


def opening(environment, random, index):
    if index % 2 == 0:
        return environment.start(), ()
    for _ in range(32):
        position = environment.start()
        keys = []
        for _ in range(2):
            if position.terminal:
                break
            chosen = random.choice(list(position.decisions()))
            keys.append(chosen.key)
            position.apply(chosen.move)
        if not position.terminal:
            return position, tuple(keys)
    raise ValueError(f"No nonterminal opening with two decisions in {environment.id}")


def match(environment, encoder, policy, opponent, *, seat, position, opponent_rng,
          policy_rng, meter, settings, archive=None):
    started = perf_counter()
    first = position.steps
    meter.counts["matches_started"] += 1
    status = result_for(position, settings.max_moves, seat)
    try:
        while status is None:
            meter.before_decision()
            if seat == position.seat:
                move = policy(position, policy_rng, meter)
            else:
                move = opponent_move(opponent, encoder, position, opponent_rng, meter, settings, archive)
            meter.apply(position, move)
            status = result_for(position, settings.max_moves, seat)
    except BudgetExhausted:
        meter.counts["budget_stop_games"] += 1
        raise
    meter.counts[f"matches_{status}"] += 1
    return {"outcome": status, "moves": position.steps - first, "seconds": perf_counter() - started}


def panel(environment, encoder, policy, settings, seed, *, archive=None, count_caps=False,
          purpose="scoring"):
    if purpose not in ("scoring", "heldout"):
        raise ValueError(f"Unknown panel purpose: {purpose}")
    opponents = ("uniform", "uct", "source_archive") if settings.size == "final" else ("uniform", "greedy", "uct")
    meter = Meter(phase=purpose)
    opponents_result = {}
    for name in opponents:
        games = []
        for i in range(settings.pairs_per_opponent):
            position, keys = opening(environment, rng(settings.split, environment.id, seed, f"{purpose}_opening", i), i)
            meter.counts["opening_moves"] += len(keys)
            for seat in (1, 2):
                opponent_purpose = f"{purpose}_opponent_{name}"
                record = match(environment, encoder, policy, name, seat=seat, position=position.copy(),
                               opponent_rng=rng(settings.split, environment.id, seed, opponent_purpose, i, seat),
                               policy_rng=rng(settings.split, environment.id, seed, f"{purpose}_actor", i, seat),
                               meter=meter, settings=settings, archive=archive)
                games.append(dict(record, seat=seat, pair=i, opening=keys,
                                  opponent_seed=stream_seed(settings.split, environment.id, seed,
                                                            opponent_purpose, i, seat)))
        counts = Counter(record["outcome"] for record in games)
        w, d, l, c = (counts[k] for k in ("W", "D", "L", "C"))
        total = w + d + l + c
        completed = w + d + l
        denominator = total if count_caps else completed
        numerator = w + .5 * d + (.5 * c if count_caps else 0)
        opponents_result[name] = {
            "wins": w, "draws": d, "losses": l, "capped": c, "cap_fraction": c / total,
            "win_rate_completed": w / completed if completed else None,
            "score_completed": (w + .5 * d) / completed if completed else None,
            "score": numerator / denominator if denominator else None, "games": games,
        }
    scores = [entry["score"] for entry in opponents_result.values()]
    return {"purpose": purpose, "split": settings.split, "pairs_per_opponent": settings.pairs_per_opponent,
            "count_caps": count_caps, "score": sum(scores) / len(scores) if None not in scores else None,
            "opponents": opponents_result, "compute": dict(meter.counts),
            "unique_openings": len({tuple(game["opening"]) for row in opponents_result.values()
                                    for game in row["games"]})}
