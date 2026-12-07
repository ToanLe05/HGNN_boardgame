import torch
from .rules import Board
from .topology import NEIGHBORS
def piece_movement_edges(board):
    return {i:{i,*[j for j in NEIGHBORS[i] if not board.points[j]]} for i,p in enumerate(board.points) if p}
def create_watermelon_hyperedges(board=None):
    board=Board() if board is None else board;edges=[{i,*ns} for i,ns in enumerate(NEIGHBORS)]+list(piece_movement_edges(board).values())
    h=torch.zeros((21,len(edges)))
    for i,nodes in enumerate(edges):h[sorted(nodes),i]=1
    return h
