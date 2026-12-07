import torch
from .rules import Board
from .topology import neighbors
def create_hex_hyperedges(board=None):
    b=Board() if board is None else board;n=b.size;edges=[{i,*ns} for i,ns in enumerate(neighbors(n))];h=torch.zeros((169,len(edges)))
    for k,e in enumerate(edges):h[[i//n*13+i%n for i in e],k]=1
    return h
