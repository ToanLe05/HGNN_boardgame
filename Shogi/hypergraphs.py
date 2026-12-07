"""Movement hyperedges per board piece and legal-drop hyperedges per hand slot."""
import torch
import pyffish as sf
from .rules import Board,VARIANT,from_native,parse_move,legal_native_moves
from .topology import NUM_NODES,hand_node


def piece_movement_edges(board):
    edges={node:{node} for node in sorted(board.pieces)}
    edges.update({node:{node} for node in range(81,NUM_NODES)})
    fen=sf.get_fen(VARIANT,board._native_root,list(board._native_moves)).split()
    for sente in (True,False):
        fen[1]='w' if sente else 'b'
        for raw in legal_native_moves(' '.join(fen),[]):
            source,target,drop,_=parse_move(from_native(raw))
            if board.pieces.get(target,'').upper()=='K': continue
            source=hand_node(sente,drop) if drop else source
            edges[source].add(target)
    return edges


def create_shogi_hyperedges(board=None):
    edges=piece_movement_edges(Board() if board is None else board)
    H=torch.zeros((NUM_NODES,len(edges)))
    for index,nodes in enumerate(edges.values()): H[sorted(nodes),index]=1
    return H
