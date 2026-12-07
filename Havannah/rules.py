"""Havannah bridge/fork/ring with pie, retaining native HGF column labels."""
from dataclasses import dataclass
from functools import cached_property,lru_cache
REPRESENTATION_VERSION='havannah-max10-bridge-fork-ring-pie-v1'
@lru_cache(None)
def geometry(size):
    if type(size)is not int or not 2<=size<=10:raise ValueError('Havannah size must be 2..10')
    radius=size-1;cells=tuple((q,r) for r in range(-radius,radius+1) for q in range(max(-radius,-r-radius),min(radius,-r+radius)+1));index={p:i for i,p in enumerate(cells)}
    ns=tuple(tuple(index[a,b] for dq,dr in ((1,0),(0,1),(-1,1),(-1,0),(0,-1),(1,-1)) if (a:=q+dq,b:=r+dr) in index) for q,r in cells)
    corners=((radius,0),(0,radius),(-radius,radius),(-radius,0),(0,-radius),(radius,-radius))
    cm=tuple((1<<corners.index(p)) if p in corners else 0 for p in cells);em=[]
    for (q,r),corner in zip(cells,cm):
        em.append(0 if corner else sum(1<<i for i,yes in enumerate((q==radius,r==radius,q+r==-radius,q==-radius,r==-radius,q+r==radius)) if yes))
    names=tuple(chr(97+q+radius)+str(r-max(-radius,-q-radius)+1) for q,r in cells)
    return cells,ns,cm,tuple(em),names
@dataclass(frozen=True)
class Outcome:
    winner:bool|None
    termination:str
    def result(self):return '1/2-1/2' if self.winner is None else '1-0' if self.winner else '0-1'
class Board:
    def __init__(self,size=8,points=None,turn=True,swap=True,swap_available=None,moves=()):
        self.cells,self.neighbors,self.corner_masks,self.edge_masks,self.names=geometry(size);self.size=size
        points=[0]*len(self.cells) if points is None else list(points)
        if len(points)!=len(self.cells) or type(turn)is not bool or any(type(p)is not int or p not in (0,1,2) for p in points):raise ValueError('Invalid Havannah board')
        if swap_available is None:swap_available=not any(points)
        if swap_available and sum(bool(p) for p in points)>1:raise ValueError('Swap unavailable')
        self.points=tuple(points);self.turn=turn;self.swap=bool(swap);self.swap_available=bool(swap_available);self.moves=()
        self.root=dict(size=size,points=points,turn=turn,swap=self.swap,swap_available=self.swap_available)
        for m in moves:self.push(m)
    @property
    def player(self):return 1 if self.turn else 2
    def components(self,player):
        seen=set();groups=[]
        for i,p in enumerate(self.points):
            if p!=player or i in seen:continue
            group={i};seen.add(i);todo=[i];corners=edges=0
            while todo:
                a=todo.pop();corners|=self.corner_masks[a];edges|=self.edge_masks[a]
                for b in self.neighbors[a]:
                    if self.points[b]==player and b not in seen:seen.add(b);group.add(b);todo.append(b)
            groups.append((frozenset(group),corners,edges))
        return groups
    def ring(self,player):
        radius=self.size-1;boundary={i for i,(q,r) in enumerate(self.cells) if max(abs(q),abs(r),abs(q+r))==radius}
        reached={i for i in boundary if self.points[i]!=player};todo=list(reached)
        while todo:
            a=todo.pop()
            for b in self.neighbors[a]:
                if self.points[b]!=player and b not in reached:reached.add(b);todo.append(b)
        if any(p!=player and i not in reached for i,p in enumerate(self.points)):return True
        return any(i not in boundary and p==player and all(j not in reached for j in self.neighbors[i]) for i,p in enumerate(self.points))
    @cached_property
    def _outcome(self):
        for player in (1,2):
            groups=self.components(player)
            if any(c.bit_count()>=2 for _,c,_ in groups):return Outcome(player==1,'bridge')
            if any(e.bit_count()>=3 for _,_,e in groups):return Outcome(player==1,'fork')
            if self.points.count(player)>=6 and self.ring(player):return Outcome(player==1,'ring')
        return None
    def outcome(self):return self._outcome
    @property
    def legal_moves(self):
        if self.outcome():return ()
        return tuple(self.names[i] for i,p in enumerate(self.points) if not p)+(('swap',) if self.swap and self.swap_available and not self.turn and self.points.count(1)==1 and self.points.count(2)==0 else ())
    def copy(self):
        b=object.__new__(Board);b.__dict__=dict(self.__dict__);return b
    def push(self,move):
        if move not in self.legal_moves:raise ValueError('Illegal Havannah move')
        p=list(self.points)
        if move=='swap':p[p.index(1)]=2;self.swap_available=False
        else:
            p[self.names.index(move)]=self.player
            if any(self.points):self.swap_available=False
        self.points=tuple(p);self.turn=not self.turn;self.moves=(*self.moves,move);self.__dict__.pop('_outcome',None)
    def successor(self,move):
        b=self.copy();b.push(move);return b
    def position_key(self):return self.size,self.points,self.turn,self.swap,self.swap_available
    def snapshot(self):return dict(root=dict(self.root),moves=list(self.moves),representation=REPRESENTATION_VERSION)
def restore(obs):
    if obs.get('representation')!=REPRESENTATION_VERSION:raise ValueError('Incompatible Havannah representation')
    return Board(**obs['root'],moves=obs['moves'])
