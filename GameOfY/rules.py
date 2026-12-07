"""Y connects all three boundaries with one component; optional pie rule."""
from dataclasses import dataclass
from functools import cached_property
from .topology import geometry
REPRESENTATION_VERSION='game-of-y-triangle19-kadon93-pie-v1'
@dataclass(frozen=True)
class Outcome:
    winner:bool|None
    termination:str='connection'
    def result(self):return '1/2-1/2' if self.winner is None else '1-0' if self.winner else '0-1'
class Board:
    def __init__(self,size=None,variant='triangle',points=None,turn=True,swap=None,swap_available=None,moves=()):
        size=(9 if variant=='kadon93' else 11) if size is None else size
        self.neighbors,self.xy,self.edge_masks,self.names=geometry(variant,size)
        self.name_to_site={name:i for i,name in enumerate(self.names)}
        points=[0]*len(self.names) if points is None else list(points)
        if len(points)!=len(self.names) or any(type(p)is not int or p not in (0,1,2) for p in points) or type(turn)is not bool:raise ValueError('Invalid Y board')
        occupied=sum(bool(p) for p in points)
        if swap_available is None:swap_available=not occupied
        if swap_available and occupied>1:raise ValueError('Swap unavailable after multiple placements')
        self.size=size;self.variant=variant;self.points=tuple(points);self.turn=turn;self.swap=variant=='kadon93' if swap is None else bool(swap);self.swap_available=bool(swap_available);self.moves=()
        self.root=dict(variant=variant,size=size,points=points,turn=turn,swap=self.swap,swap_available=self.swap_available)
        for move in moves:self.push(move)
    @property
    def player(self):return 1 if self.turn else 2
    def components(self,player):
        seen=set();result=[]
        for i,p in enumerate(self.points):
            if p!=player or i in seen:continue
            group={i};todo=[i];seen.add(i);mask=0
            while todo:
                a=todo.pop();mask|=self.edge_masks[a]
                for b in self.neighbors[a]:
                    if self.points[b]==player and b not in seen:seen.add(b);group.add(b);todo.append(b)
            result.append((frozenset(group),mask))
        return result
    @cached_property
    def _outcome(self):
        for player in (1,2):
            if any(mask==7 for _,mask in self.components(player)):return Outcome(player==1)
        return None
    def outcome(self):return self._outcome
    @property
    def legal_moves(self):
        if self.outcome():return ()
        return tuple(self.names[i] for i,p in enumerate(self.points) if not p)+(('swap',) if self.swap and self.swap_available and not self.turn and self.points.count(1)==1 and self.points.count(2)==0 else ())
    def copy(self):
        b=object.__new__(Board);b.__dict__=dict(self.__dict__);return b
    def push(self,move):
        if move not in self.legal_moves:raise ValueError('Illegal Y move')
        points=list(self.points)
        if move=='swap':points[points.index(1)]=2;self.swap_available=False
        else:
            points[self.names.index(move)]=self.player
            if any(self.points):self.swap_available=False
        self.points=tuple(points);self.turn=not self.turn;self.moves=(*self.moves,move);self.__dict__.pop('_outcome',None)
    def successor(self,move):
        b=self.copy();b.push(move);return b
    def position_key(self):return self.variant,self.size,self.points,self.turn,self.swap,self.swap_available
    def snapshot(self):return dict(root=dict(self.root),moves=list(self.moves),representation=REPRESENTATION_VERSION)
def restore(obs):
    if obs.get('representation')!=REPRESENTATION_VERSION:raise ValueError('Incompatible Y representation')
    return Board(**obs['root'],moves=obs['moves'])
