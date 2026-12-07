"""Ludii wheel / adjacent enemy to centre; repetition is not a draw rule."""
from collections import Counter
from dataclasses import dataclass
from functools import cached_property
import re
from .topology import NEIGHBORS
REPRESENTATION_VERSION='mu-torere-ludii-1.3.14-wheel-enemy-to-centre-v1'
INITIAL=(0,1,1,1,2,2,2,2,1)
def endpoints(move):
    if not isinstance(move,str) or not re.fullmatch(r'[0-8]:[0-8]',move):raise ValueError('Invalid move')
    return tuple(map(int,move.split(':')))
def move_name(a,b):return f'{a}:{b}'
@dataclass(frozen=True)
class Outcome:
    winner: bool | None
    termination: str='no_moves_loss'
    def result(self):return '1/2-1/2' if self.winner is None else '1-0' if self.winner else '0-1'
class Board:
    def __init__(self,points=INITIAL,turn=True,moves=()):
        if len(points)!=9 or points.count(1)!=4 or points.count(2)!=4 or points.count(0)!=1 or type(turn)is not bool:
            raise ValueError('Four pieces per side and one empty site required')
        self.points=tuple(points);self.turn=turn;self.moves=()
        self.root=dict(points=list(points),turn=turn);self.counts=Counter([self.position_key()])
        for move in moves:self.push(move)
    @property
    def player(self):return 1 if self.turn else 2
    def position_key(self):return self.points,self.turn
    @cached_property
    def legal_moves(self):
        return tuple(move_name(a,b) for a,p in enumerate(self.points) if p==self.player
                     for b in NEIGHBORS[a] if not self.points[b] and
                     (b!=0 or any(self.points[j]==3-self.player for j in NEIGHBORS[a])))
    def outcome(self):return None if self.legal_moves else Outcome(not self.turn)
    def copy(self):
        b=object.__new__(Board);b.__dict__=dict(self.__dict__);b.counts=self.counts.copy();return b
    def push(self,move):
        if move not in self.legal_moves:raise ValueError('Illegal Mu Torere move')
        a,b=endpoints(move);p=list(self.points);p[b],p[a]=p[a],0;self.points=tuple(p)
        self.turn=not self.turn;self.moves=(*self.moves,move);self.counts[self.position_key()]+=1
        self.__dict__.pop('legal_moves',None)
    def successor(self,move):
        b=self.copy();b.push(move);return b
    def snapshot(self):return dict(root=dict(self.root),moves=list(self.moves),representation=REPRESENTATION_VERSION)
def restore(observation):
    if observation.get('representation')!=REPRESENTATION_VERSION:raise ValueError('Incompatible Mu Torere representation')
    return Board(**observation['root'],moves=observation['moves'])
