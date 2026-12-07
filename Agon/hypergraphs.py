import torch
from .rules import Board,endpoints
def create_agon_hyperedges(board=None):
    board=Board() if board is None else board;edges={i:{i} for i,p in enumerate(board.points) if p}
    for color in (True,False):
        view=board.copy();view.turn=color
        for key in ('release_sources','move_data','_outcome','legal_moves'):view.__dict__.pop(key,None)
        for move in view.legal_moves:
            a,b=endpoints(move);edges[a].add(b)
    h=torch.zeros((91,len(edges)))
    for k,e in enumerate(edges.values()):h[sorted(e),k]=1
    return h
