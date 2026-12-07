import torch
from .rules import Board
def create_havannah_hyperedges(b=None):
    b=Board() if b is None else b;edges=[{i,*ns} for i,ns in enumerate(b.neighbors)]
    edges.extend({i for i,e in enumerate(b.edge_masks) if e&(1<<k)} for k in range(6))
    for p in (1,2):edges.extend(g for g,c,e in b.components(p))
    h=torch.zeros((271,len(edges)))
    for k,e in enumerate(edges):
        if e:h[sorted(e),k]=1
    return h
