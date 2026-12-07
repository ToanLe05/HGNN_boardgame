import torch
from .rules import Board
def create_game_of_y_hyperedges(board=None):
    board=Board() if board is None else board
    edges=board.lines if hasattr(board,'lines') else [{i,*ns} for i,ns in enumerate(board.neighbors)]
    h=torch.zeros((190,len(edges)))
    for k,e in enumerate(edges):h[list(e),k]=1
    return h
