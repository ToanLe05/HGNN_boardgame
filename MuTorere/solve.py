"""Exact finite-state retrograde analysis; histories do not alter the rules."""
from collections import deque,defaultdict
from functools import lru_cache
from itertools import combinations
from .rules import Board
@lru_cache(None)
def tablebase():
    boards={}
    for empty in range(9):
        for white in combinations([i for i in range(9) if i!=empty],4):
            points=[2]*9;points[empty]=0
            for i in white:points[i]=1
            for turn in (True,False):
                b=Board(points,turn);boards[b.position_key()]=b
    edges={k:[(m,b.successor(m).position_key()) for m in b.legal_moves] for k,b in boards.items()}
    previous=defaultdict(list);remaining={k:len(e) for k,e in edges.items()}
    values={k:0 for k in boards};distance={k:0 for k in boards};queue=deque()
    for k,e in edges.items():
        if not e:values[k]=-1;queue.append(k)
        for _,child in e:previous[child].append(k)
    longest=defaultdict(int)
    while queue:
        child=queue.popleft()
        for parent in previous[child]:
            if values[parent]:continue
            if values[child]==-1:
                values[parent]=1;distance[parent]=distance[child]+1;queue.append(parent)
            else:
                remaining[parent]-=1;longest[parent]=max(longest[parent],distance[child]+1)
                if remaining[parent]==0:
                    values[parent]=-1;distance[parent]=longest[parent];queue.append(parent)
    return boards,edges,values,distance
class ExactTeacher:
    def label(self,board):
        if board.outcome() is not None:raise ValueError('Need a nonterminal position')
        _,edges,values,distance=tablebase();key=board.position_key()
        choices=edges[key];value=values[key]
        best=[(m,k) for m,k in choices if -values[k]==value]
        move,child=min(best,key=lambda x:(distance[x[1]] if value==1 else -distance[x[1]] if value==-1 else 0,x[0]))
        return dict(target=move,value=value,teacher='exact_retrograde_v1',distance=distance[key])
