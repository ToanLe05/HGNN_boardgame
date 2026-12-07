"""Standard Hex with piece-swap, board-size-aware coordinates and full history."""
from dataclasses import dataclass
from functools import cached_property
import re
from .topology import neighbors
REPRESENTATION_VERSION='hex-max13-standard-swap-pieces-v1'
def move_site(move,size=13):
    if not isinstance(move,str) or not re.fullmatch(r'[a-m](?:[1-9]|1[0-3])',move):raise ValueError('Invalid Hex coordinate')
    r,c=int(move[1:])-1,ord(move[0])-97
    if not 0<=r<size or not 0<=c<size:raise ValueError('Outside board')
    return r*size+c
def move_name(index,size=13):
    if type(index)is not int or not 0<=index<size*size:raise ValueError('Invalid cell')
    return chr(97+index%size)+str(index//size+1)
@dataclass(frozen=True)
class Outcome:
    winner:bool|None
    termination:str='connection'
    def result(self):return '1/2-1/2' if self.winner is None else '1-0' if self.winner else '0-1'
class Board:
    def __init__(self,size=13,points=None,turn=True,swap=True,swap_available=None,moves=()):
        if type(size)is not int or not 2<=size<=13:raise ValueError('Hex size must be 2..13')
        points=[0]*(size*size) if points is None else list(points)
        if len(points)!=size*size or any(type(p)is not int or p not in (0,1,2) for p in points) or type(turn)is not bool:raise ValueError('Invalid Hex board')
        occupied=sum(bool(p) for p in points)
        if swap_available is None:swap_available=not occupied
        if swap_available and occupied>1:raise ValueError('Swap unavailable after multiple placements')
        self.size=size;self.points=tuple(points);self.turn=turn;self.swap=bool(swap);self.swap_available=bool(swap_available);self.moves=()
        self.root=dict(size=size,points=points,turn=turn,swap=self.swap,swap_available=self.swap_available)
        for move in moves:self.push(move)
    @property
    def player(self):return 1 if self.turn else 2
    @cached_property
    def _outcome(self):
        ns=neighbors(self.size);n=self.size
        for player in (1,2):
            seen={i for i,p in enumerate(self.points) if p==player and (i//n==0 if player==1 else i%n==0)};todo=list(seen)
            while todo:
                i=todo.pop()
                if i//n==n-1 if player==1 else i%n==n-1:return Outcome(player==1)
                for j in ns[i]:
                    if self.points[j]==player and j not in seen:seen.add(j);todo.append(j)
        return None
    def outcome(self):return self._outcome
    @property
    def legal_moves(self):
        if self.outcome():return ()
        moves=tuple(move_name(i,self.size) for i,p in enumerate(self.points) if not p)
        return moves+(('swap',) if self.swap and self.swap_available and not self.turn and self.points.count(1)==1 and self.points.count(2)==0 else ())
    def copy(self):
        b=object.__new__(Board);b.__dict__=dict(self.__dict__);return b
    def push(self,move):
        if move not in self.legal_moves:raise ValueError('Illegal Hex move')
        p=list(self.points)
        if move=='swap':
            site=p.index(1);p[site]=0;p[(site%self.size)*self.size+site//self.size]=2;self.swap_available=False
        else:
            p[move_site(move,self.size)]=self.player
            if len(self.moves)>0 or sum(bool(v) for v in self.points)>0:self.swap_available=False
        self.points=tuple(p);self.turn=not self.turn;self.moves=(*self.moves,move);self.__dict__.pop('_outcome',None)
    def successor(self,move):
        b=self.copy();b.push(move);return b
    def position_key(self):return self.size,self.points,self.turn,self.swap,self.swap_available
    def snapshot(self):return dict(root=dict(self.root),moves=list(self.moves),representation=REPRESENTATION_VERSION)
def restore(obs):
    if obs.get('representation')!=REPRESENTATION_VERSION:raise ValueError('Incompatible Hex rules')
    return Board(**obs['root'],moves=obs['moves'])
