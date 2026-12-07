"""Like Chess: one movement hyperedge per occupied intersection, both colors."""
import torch
import pyffish as sf
from .rules import Board, VARIANT, endpoints


def piece_movement_edges(board):
    pieces = board.pieces
    edges = {node: {node} for node in sorted(pieces)}
    fields = board.fen.split()
    for color in ('w', 'b'):
        fields[1] = color
        # Hypothetical opposite turn is only for local movement topology, not
        # a playable history or adjudication. Do not pass through Board validation.
        for move in sf.legal_moves(VARIANT, ' '.join(fields), []):
            source, target = endpoints(move)
            if pieces.get(target, '').upper() != 'K':
                edges[source].add(target)
    return edges


def create_xiangqi_hyperedges(board=None):
    edges = piece_movement_edges(Board() if board is None else board)
    H = torch.zeros((90, len(edges)))
    for i, nodes in enumerate(edges.values()):
        H[sorted(nodes), i] = 1
    return H
