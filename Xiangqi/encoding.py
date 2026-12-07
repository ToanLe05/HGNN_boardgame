"""90 intersections, absolute red-oriented coordinates; no teacher inputs."""
import torch
from .rules import PIECES

FEATURE_NAMES = tuple(f'{side}_{p}' for side in ('red','black') for p in PIECES) + (
    'empty', 'file', 'rank', 'red_to_move', 'red_palace', 'black_palace',
    'red_territory', 'crossed_soldier', 'in_check', 'no_capture_clock',
    'repetition_count', 'history_length')
STATE_FEATURE_DIM = len(FEATURE_NAMES)


def board_to_tensor(board):
    x = torch.zeros((90, STATE_FEATURE_DIM))
    pieces = board.pieces
    repetitions = board.position_counts()[' '.join(board.fen.split()[:2])]
    for node in range(90):
        rank, file = divmod(node, 9)
        piece = pieces.get(node)
        x[node, 14] = piece is None
        if piece:
            x[node, PIECES.index(piece.upper()) + (0 if piece.isupper() else 7)] = 1
        x[node, 15:] = torch.tensor([
            file/8, rank/9, board.turn,
            3 <= file <= 5 and rank <= 2, 3 <= file <= 5 and rank >= 7,
            rank <= 4,
            piece == 'P' and rank >= 5 or piece == 'p' and rank <= 4,
            board.is_check(), min(board.halfmove_clock, 120)/120,
            min(repetitions, 3)/3, min(len(board.moves), 1000)/1000])
    return x
