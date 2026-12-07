"""Variable legal candidates with cannon screen/horse leg/elephant eye context."""
import torch
from .rules import endpoints, square_name

ACTION_FEATURE_NAMES = ('capture', 'check', 'cannon', 'horse', 'elephant',
                        'soldier_crosses_river', 'successor_repetition', 'no_capture_clock')
ACTION_FEATURE_DIM = len(ACTION_FEATURE_NAMES)
ACTION_SIZE = 90*90


def move_to_action(move):
    source, target = endpoints(move)
    return source*90+target


def action_to_move(index):
    if type(index) is not int or not 0 <= index < ACTION_SIZE:
        raise ValueError('Action index out of range')
    source, target = divmod(index, 90)
    return square_name(source)+square_name(target)


def move_footprint(board, move):
    source, target = endpoints(move)
    sr, sf = divmod(source, 9)
    tr, tf = divmod(target, 9)
    kind = board.pieces[source].upper()
    nodes = {source, target}
    if sr == tr or sf == tf:
        step = (9 if tr > sr else -9) if sf == tf else (1 if tf > sf else -1)
        nodes.update(range(source+step, target, step))
    elif kind == 'N':
        nodes.add(source + ((9 if tr > sr else -9) if abs(tr-sr) == 2 else (1 if tf > sf else -1)))
    elif kind == 'B':
        nodes.add(((sr+tr)//2)*9+(sf+tf)//2)
    return sorted(nodes)


def legal_candidates(board):
    return [] if board.outcome() is not None else list(board.legal_moves)


def encode_candidates(board, moves):
    moves = list(moves)
    legal, pieces, counts = set(legal_candidates(board)), board.pieces, board.position_counts()
    features = torch.zeros((len(moves), ACTION_FEATURE_DIM))
    related = torch.zeros((len(moves), 90))
    for i, move in enumerate(moves):
        if move not in legal:
            raise ValueError(f'Illegal candidate: {move}')
        source, target = endpoints(move)
        kind = pieces[source].upper()
        after = board.successor(move)
        crossing = kind == 'P' and (source//9 <= 4) != (target//9 <= 4)
        repetitions = counts[' '.join(after.fen.split()[:2])]+1
        features[i] = torch.tensor([target in pieces, after.is_check(), kind == 'C',
            kind == 'N', kind == 'B', crossing, min(repetitions,3)/3,
            min(after.halfmove_clock,120)/120])
        related[i, move_footprint(board, move)] = 1
    return dict(node_mask=torch.ones(related.shape[1], dtype=torch.bool), **{'source': torch.tensor([endpoints(m)[0] for m in moves], dtype=torch.long),
            'target': torch.tensor([endpoints(m)[1] for m in moves], dtype=torch.long),
            'related': related, 'features': features})
