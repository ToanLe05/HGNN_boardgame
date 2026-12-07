"""Absolute ownership, coordinates, rule flag and line context on 64 cells."""
import torch
from .topology import xyz, lines_by_site
from .rules import move_site

FEATURE_NAMES = ('empty', 'p1', 'p2', 'p1_to_move', 'x', 'y', 'z', 'playable',
                 'winning_line_degree', 'friendly_line_neighbors', 'enemy_line_neighbors',
                 'occupied_fraction', 'last_site', 'ludii56')
STATE_FEATURE_DIM = len(FEATURE_NAMES)

def board_to_tensor(board):
    features = torch.zeros((64, STATE_FEATURE_DIM))
    last = move_site(board.moves[-1]) if board.moves else -1
    occupied = sum(p != 0 for p in board.points)/64
    terminal = board.outcome() is not None
    for i, p in enumerate(board.points):
        x, y, z = xyz(i)
        lines = lines_by_site(board.variant)[i]
        related = {j for line in lines for j in line if j != i}
        features[i, p] = 1
        features[i, 3:] = torch.tensor([
            board.turn, x/3, y/3, z/3, p == 0 and not terminal, len(lines)/7,
            sum(board.points[j] == board.player for j in related)/21,
            sum(board.points[j] == 3-board.player for j in related)/21,
            occupied, i == last, board.variant == 'ludii56'])
    return features
