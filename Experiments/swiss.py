"""Score-based Swiss pairing with a reserved way to finish without rematches."""
from dataclasses import dataclass
from itertools import combinations
import math
import random

import networkx as nx

from hgnn_boardgame.population import tournament_schedule


@dataclass(frozen=True)
class SwissFitnessSettings:
    rounds: int = 2
    games_per_pair: int = 2
    opening_plies: int = 2
    max_plies: int = 1000
    temperature: float = 1.
    seed: int = 10729
    draw_score: float = 0.
    pairing_draw_score: float = .5
    pair_attempts: int = 3

    def __post_init__(self):
        for name, minimum in (('rounds', 1), ('games_per_pair', 2), ('opening_plies', 0),
                              ('max_plies', 1), ('seed', 0), ('pair_attempts', 1)):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f'Swiss {name} must be an integer >= {minimum}')
        if self.games_per_pair % 2:
            raise ValueError('Swiss games_per_pair must be even to balance seats')
        for name in ('temperature', 'draw_score', 'pairing_draw_score'):
            value = getattr(self, name)
            maximum = math.inf if name == 'temperature' else 1
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= maximum:
                raise ValueError(f'Invalid Swiss {name}: {value!r}')

    @property
    def games_per_agent(self):
        return self.rounds * self.games_per_pair


def swiss_settings(cfg, options=None, *, opening_plies=2):
    """Resolve fitness options, giving the notebook's values precedence."""
    if options is not None and not isinstance(options, dict):
        raise ValueError('Swiss fitness options must be an object')
    evolution = cfg['evolution']
    defaults = dict(games_per_pair=evolution['fitness_games_per_pair'],
                    max_plies=evolution['fitness_max_plies'],
                    temperature=evolution['fitness_temperature'],
                    opening_plies=opening_plies, seed=cfg['seed'] + 9000)
    result = SwissFitnessSettings(**(defaults | (options or {})))
    if result.rounds >= evolution['population_size']:
        raise ValueError('Swiss rounds must be less than population_size to avoid rematches')
    return result


class SwissPairing:
    def __init__(self, population_size, rounds, seed):
        self.seed_order = list(range(population_size))
        random.Random(seed).shuffle(self.seed_order)
        self._seed_rank = {agent: rank for rank, agent in enumerate(self.seed_order)}
        self._played = set()
        self._rounds_left = rounds
        # Start with a set of disjoint complete rounds. Keep enough in reserve
        # so a locally good score pairing cannot strand a later round.
        full_schedule = tournament_schedule(population_size, 2 * (population_size - 1))
        self._reserve = [set() for _ in range(population_size - 1)]
        for left, right, round_index in full_schedule[::2]:
            pair = tuple(sorted((self.seed_order[left], self.seed_order[right])))
            self._reserve[round_index].add(pair)

    @staticmethod
    def _matching(graph):
        return {tuple(sorted(pair)) for pair in nx.max_weight_matching(graph, maxcardinality=True)}

    def next_round(self, points):
        if self._rounds_left < 1:
            raise ValueError('The Swiss tournament has already been paired')
        order = sorted(self.seed_order, key=lambda agent: (-points[agent], self._seed_rank[agent]))
        rank = {agent: index for index, agent in enumerate(order)}
        pairs_per_round = len(order) // 2
        score_weight = pairs_per_round * (len(order) - 1) + 1
        graph = nx.Graph()
        graph.add_nodes_from(order)
        for left, right in combinations(order, 2):
            if tuple(sorted((left, right))) in self._played:
                continue
            gap = abs(points[left] - points[right])
            graph.add_edge(left, right, weight=-(score_weight * gap + rank[right] - rank[left]))

        pairs = self._matching(graph)
        rounds_remaining = self._rounds_left - 1
        reserve = [round_pairs for round_pairs in self._reserve if pairs.isdisjoint(round_pairs)]
        if len(reserve) < rounds_remaining:
            future = graph.copy()
            future.remove_edges_from(pairs)
            for round_pairs in reserve:
                future.remove_edges_from(round_pairs)
            while len(reserve) < rounds_remaining:
                round_pairs = self._matching(future)
                if len(round_pairs) != pairs_per_round:
                    break
                reserve.append(round_pairs)
                future.remove_edges_from(round_pairs)
            if len(reserve) < rounds_remaining:
                pairs = max(self._reserve, key=lambda match: sum(graph[a][b]['weight'] for a, b in match))
                reserve = [round_pairs for round_pairs in self._reserve if round_pairs != pairs]

        if len(pairs) != pairs_per_round:
            raise RuntimeError('Could not pair the whole Swiss round without rematches')
        self._played.update(pairs)
        self._reserve = reserve
        self._rounds_left = rounds_remaining
        ordered_pairs = [tuple(sorted(pair, key=rank.__getitem__)) for pair in pairs]
        return sorted(ordered_pairs, key=lambda pair: rank[pair[0]])
