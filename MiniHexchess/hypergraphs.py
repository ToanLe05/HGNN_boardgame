import torch
from .rules import Board,NAMES,INDEX,endpoints
def create_mini_hexchess_hyperedges(board=None):
    b=Board() if board is None else board;edges=[]
    for i,name in enumerate(NAMES):
        c,r=ord(name[0])-97,int(name[1])-1
        edges.append({i,*[INDEX[chr(97+cc)+str(rr+1)] for dc,dr in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,-1)) if 0<=(cc:=c+dc)<7 and 0<=(rr:=r+dr)<7 and chr(97+cc)+str(rr+1) in INDEX]})
    piece_edges={i:{i} for i in b.pieces}
    for m in b.engine_moves:
        a,c=endpoints(m);piece_edges[a].add(c)
    edges.extend(piece_edges.values());h=torch.zeros((37,len(edges)))
    for k,e in enumerate(edges):h[sorted(e),k]=1
    return h
