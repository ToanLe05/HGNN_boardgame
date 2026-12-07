import torch
from .topology import N,ADJACENT,JUMPS

def create_toono_hyperedges(board=None):
    edges=[{i,*neighbors} for table in (ADJACENT,JUMPS) for i,neighbors in enumerate(table)]
    if board is not None:
        for i,p in enumerate(board.points):
            if p:edges.append({i,*(j for j in JUMPS[i] if board.points[j]!=p)})
    h=torch.zeros((N,len(edges)))
    for k,edge in enumerate(edges):h[sorted(edge),k]=1
    return h
