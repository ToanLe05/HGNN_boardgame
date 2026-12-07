import torch
from .topology import EDGES
def create_mu_torere_hyperedges(board=None):
    edges=[*EDGES,tuple(range(9))];h=torch.zeros((9,len(edges)))
    for k,e in enumerate(edges):h[list(e),k]=1
    return h
