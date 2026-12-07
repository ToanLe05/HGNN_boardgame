"""Versioned, diagnostic replay metadata. Never used as a training target."""
from functools import lru_cache
from importlib import import_module
import json
import math


_FIELDS = ('total', 'empty', 'ally_occupied', 'enemy_occupied')
_DEFINITIONS = {
    'Agon': 'move_destinations_and_new_custodial_captures',
    'Bizingo': 'move_destinations_and_custodial_captures',
    'Checker': 'step_or_jump_landings_and_captured_pieces',
    'Go': 'area_without_komi_and_immediately_capturable_stones',
    'Hex': 'stones_and_adjacent_empty_frontier',
    'GameOfY': 'stones_and_adjacent_empty_frontier',
    'Havannah': 'stones_and_adjacent_empty_frontier',
    'MiniHexchess': 'king_safe_move_destinations',
    'MuTorere': 'move_destinations',
    'Qubic': 'stones_and_empty_cells_on_unblocked_own_lines',
    'ScoreFour': 'stones_and_playable_cells_on_unblocked_own_lines',
    'Shogi': 'king_safe_move_and_drop_destinations',
    'Toono': 'jump_destinations_and_captures',
    'WatermelonChess': 'move_destinations_and_surround_captures',
    'Xiangqi': 'king_safe_move_destinations',
}
_SIDES = ('agent', 'opponent')


def _module(game, name):
    return import_module(f'{game}.{name}')


def _ownership(game, board):
    if game in ('Shogi', 'Xiangqi', 'MiniHexchess'):
        return {node: piece.isupper() for node, piece in board.pieces.items()}
    owner = getattr(_module(game, 'rules'), 'owner', int)
    return {node: owner(piece) == 1 for node, piece in enumerate(board.points) if piece}


def _go_control(board, owners):
    controlled = [{node for node in owners if not owners[node]},
                  {node for node in owners if owners[node]}]
    visited = set(owners)
    for start in range(len(board.points)):
        if start in visited:
            continue
        pending = [start]
        visited.add(start)
        region = {start}
        boundary = set()
        while pending:
            for node in board.neighbors[pending.pop()]:
                if node in owners:
                    boundary.add(owners[node])
                elif node not in visited:
                    pending.append(node)
                    region.add(node)
                    visited.add(node)
        if len(boundary) == 1:
            controlled[boundary.pop()].update(region)
    for stones, liberties in board.groups:
        if len(liberties) == 1:
            side = not owners[next(iter(stones))]
            view = board.copy()
            view.turn = side
            points, captured, _ = view.trial(next(iter(liberties)))
            if points not in board.seen:
                controlled[side].update(captured)
    return controlled


def _movement_control(game, board, colors):
    if game in ('Shogi', 'Xiangqi'):
        edges = _module(game, 'hypergraphs').piece_movement_edges(board)
        if game == 'Shogi':
            hand_node = _module(game, 'topology').hand_node
            for side in (False, True):
                for piece in _module(game, 'rules').HAND_TYPES:
                    node = hand_node(side, piece)
                    colors[node] = side
        result = [set(), set()]
        for source, targets in edges.items():
            result[colors[source]].update(targets - {source})
        return result
    if game == 'MiniHexchess':
        rules = _module(game, 'rules')
        result = [set(), set()]
        fields = board.fen.split()
        for side in (False, True):
            fields[1] = 'w' if side else 'b'
            for move in rules._legal(' '.join(fields)):
                _, target = rules.endpoints(move)
                if board.pieces.get(target, '').upper() != 'K':
                    result[side].add(target)
        return result
    rules = _module(game, 'rules')
    result = [set(), set()]
    for side in (False, True):
        view = board.copy()
        view.turn = side
        for key in ('release_sources', 'move_data', '_outcome', 'legal_moves'):
            view.__dict__.pop(key, None)
        cells = result[side]
        if game == 'Checker':
            for info in view.move_data.values():
                cells.update(info.path[1:])
                cells.update(info.captured)
        elif game == 'Agon':
            for move, (_, flags) in view.move_data.items():
                cells.add(rules.endpoints(move)[1])
                cells.update(flags - view.captured)
        elif game == 'WatermelonChess':
            for move, victim in view.move_data.items():
                cells.add(rules.endpoints(move)[1])
                if victim >= 0:
                    cells.add(victim)
        else:
            for move in view.legal_moves:
                cells.add(rules.endpoints(move)[1])
                if game == 'Bizingo':
                    cells.update(view.resolve(move)[1])
    return result


def position_control(game, board):
    """Return counts for player 2 and player 1, each from its own perspective."""
    owners = _ownership(game, board)
    if game == 'Go':
        control = _go_control(board, owners)
    elif game in ('Hex', 'GameOfY', 'Havannah', 'Qubic', 'ScoreFour'):
        control = [{node for node in owners if not owners[node]},
                   {node for node in owners if owners[node]}]
        if game in ('Qubic', 'ScoreFour'):
            playable = ({column + 16*height for column, height in enumerate(board.heights)
                         if height < 4} if game == 'ScoreFour'
                        else set(range(len(board.points))) - owners.keys())
            for line in board.lines:
                sides = {owners[node] for node in line if node in owners}
                if len(sides) == 1:
                    control[sides.pop()].update(playable.intersection(line))
        else:
            neighbors = (_module(game, 'topology').neighbors(board.size)
                         if game == 'Hex' else board.neighbors)
            for node, side in owners.items():
                control[side].update(other for other in neighbors[node] if other not in owners)
    else:
        control = _movement_control(game, board, owners.copy())

    def counts(cells, side):
        ally = sum(owners.get(node) is side for node in cells)
        enemy = sum(owners.get(node) is (not side) for node in cells)
        return dict(total=len(cells), empty=len(cells)-ally-enemy,
                    ally_occupied=ally, enemy_occupied=enemy)

    return tuple(dict(agent=counts(control[side], side), opponent=counts(control[not side], side))
                 for side in (False, True))


def _native(snapshot):
    return snapshot.get('native', snapshot)


class ReplayDetails:
    """Derive board diagnostics from the stored observations, including legacy rows."""
    def __init__(self, game, restore):
        self.game = game
        self.restore = restore
        self.definition = f'{game}:{_DEFINITIONS[game]}:v1'
        self._position = lru_cache(maxsize=512)(self._measure)
        self._summary = lru_cache(maxsize=16)(self._measure_game)

    def _measure(self, serialized):
        board = self.restore(json.loads(serialized))
        return bool(board.turn), position_control(self.game, board)

    def _measure_game(self, serialized, start):
        terminal = json.loads(serialized)
        history = _native(terminal)['moves']
        if type(start) is not int or not 0 <= start < len(history):
            raise ValueError('Invalid replay game start ply')
        root = json.loads(serialized)
        _native(root)['moves'] = history[:start]
        board = self.restore(root)
        sums = [{side: dict.fromkeys(_FIELDS, 0) for side in _SIDES} for _ in range(2)]
        for index in range(start, len(history)+1):
            for player, counts in enumerate(position_control(self.game, board)):
                for side in _SIDES:
                    for key in _FIELDS:
                        sums[player][side][key] += counts[side][key]
            if index < len(history):
                board.push(history[index])
        positions = len(history)-start+1
        return tuple(dict(positions=positions, sums=totals,
                          means={side: {key: value/positions for key, value in values.items()}
                                 for side, values in totals.items()})
                     for totals in sums)

    @staticmethod
    def _key(observation):
        return json.dumps(observation, sort_keys=True, separators=(',', ':'))

    def enrich(self, rows):
        """Return enriched copies. Unknown historic behavior probabilities stay null."""
        enriched = []
        for original in rows:
            row = dict(original)
            side, observed = self._position(self._key(row['obs']))
            end = self._key(row['terminal'] if row['done'] else row['next'])
            _, successor = self._position(end)
            control = dict(definition=self.definition, obs=observed[side], end=successor[side])
            start = row.get('game_start_ply')
            ply = len(_native(row['obs'])['moves'])
            if start is not None and (type(start) is not int or not 0 <= start <= ply):
                raise ValueError('Invalid replay game start ply')
            if row['done'] and start is not None:
                control['game'] = self._summary(end, start)[side]
            probability = row.get('behavior_probability')
            if probability is not None and (not math.isfinite(probability) or not 0 < probability <= 1):
                raise ValueError('Invalid replay behavior probability')
            row.update(agent_side='player_1' if side else 'player_2',
                       behavior_probability=probability, behavior_seed=row.get('behavior_seed'),
                       ply=ply, control=control)
            enriched.append(row)
        return enriched
