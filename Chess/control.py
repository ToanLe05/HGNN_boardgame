"""Unique attacked squares, partitioned by occupancy relative to the learner.

Includes defended friendly pieces and attacks by pinned pieces (python-chess
attack semantics). Pawn pushes and castling are not attacks. Overlapping attacks
count once per side. Sample initial position plus every played half-move.
"""
import chess

SIDES = ('agent', 'opponent')
FIELDS = ('total', 'ally_occupied', 'enemy_occupied', 'empty')
DEFINITION = 'unique_attacks_initial_and_each_ply_v1'


def controlled_squares(board, agent_color):
    allied = set(chess.SquareSet(board.occupied_co[agent_color]))
    enemy = set(chess.SquareSet(board.occupied_co[not agent_color]))
    result = {}
    for name, color in (('agent', agent_color), ('opponent', not agent_color)):
        squares = set()
        for square in chess.SquareSet(board.occupied_co[color]):
            squares.update(board.attacks(square))
        result[name] = dict(total=len(squares), ally_occupied=len(squares & allied),
                            enemy_occupied=len(squares & enemy),
                            empty=len(squares - allied - enemy))
    return result


def game_control(game):
    """Reconstruct from the complete game log; reject inconsistent trajectories."""
    board = chess.Board()
    for uci in game['opening'].split():
        board.push_uci(uci)
    color = game['color'] == 'white'
    totals = {side: dict.fromkeys(FIELDS, 0) for side in SIDES}
    positions = 0
    def sample():
        nonlocal positions
        measured = controlled_squares(board, color)
        for side in SIDES:
            for key in FIELDS:
                totals[side][key] += measured[side][key]
        positions += 1
    sample()
    for uci in game['moves']:
        board.push_uci(uci)
        sample()
    if board.fen() != game['final_fen'] or board.outcome(claim_draw=False) is None:
        raise ValueError('Control statistics require a consistent, completed game')
    return dict(definition=DEFINITION, positions=positions, sums=totals,
                means={side: {key: value / positions for key, value in totals[side].items()}
                       for side in SIDES})


def accumulate_control(statistics, measured, color):
    """Equal game weight for requested average; also retain position-weighted mean."""
    if not statistics:
        statistics.update(definition=DEFINITION, games=0, positions=0,
                          scope='lifetime_self_play_collection_not_current_policy_evaluation',
                          colors={'white': 0, 'black': 0},
                          game_mean_sums={s: dict.fromkeys(FIELDS, 0.) for s in SIDES},
                          position_sums={s: dict.fromkeys(FIELDS, 0) for s in SIDES})
    if statistics['definition'] != DEFINITION or measured['definition'] != DEFINITION:
        raise ValueError('Incompatible control statistic definition')
    statistics['games'] += 1
    statistics['positions'] += measured['positions']
    statistics['colors'][color] += 1
    for side in SIDES:
        for key in FIELDS:
            statistics['game_mean_sums'][side][key] += measured['means'][side][key]
            statistics['position_sums'][side][key] += measured['sums'][side][key]
    statistics['mean_per_game'] = {
        s: {k: v / statistics['games'] for k, v in values.items()}
        for s, values in statistics['game_mean_sums'].items()}
    statistics['mean_per_position'] = {
        s: {k: v / statistics['positions'] for k, v in values.items()}
        for s, values in statistics['position_sums'].items()}
