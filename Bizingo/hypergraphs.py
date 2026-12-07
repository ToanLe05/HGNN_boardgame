import torch
from .topology import N,ORTHOGONAL,MOVEMENT

def create_bizingo_hyperedges(board=None):
    edges=[{i,*ns} for neighbors in (ORTHOGONAL,MOVEMENT) for i,ns in enumerate(neighbors)]
    if board is not None:
        for i,p in enumerate(board.points):
            if p:edges.append({i,*(j for j in MOVEMENT[i] if board.points[j]==0)})
    h=torch.zeros((N,len(edges)))
    for k,edge in enumerate(edges):h[sorted(edge),k]=1
    return h
