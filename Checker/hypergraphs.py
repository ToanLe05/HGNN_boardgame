import torch
from .rules import Board,owner
def piece_movement_edges(board):
    edges={i:{i} for i,p in enumerate(board.points) if p}
    for color in (True,False):
        view=board.copy();view.turn=color
        for key in ('move_data','_outcome'):view.__dict__.pop(key,None)
        for info in view.move_data.values():edges[info.path[0]].update(info.path[1:]);edges[info.path[0]].update(info.captured)
    return edges
def create_checker_hyperedges(board=None):
    edges=piece_movement_edges(Board() if board is None else board);h=torch.zeros((64,len(edges)))
    for k,e in enumerate(edges.values()):h[sorted(e),k]=1
    return h
