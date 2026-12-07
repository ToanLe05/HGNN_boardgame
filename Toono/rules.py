"""Toono: landing at exact shortest graph distance three captures one enemy."""
from dataclasses import dataclass
from functools import cached_property
import re
from .topology import N,INITIAL,JUMPS,NAMES,INDEX
REPRESENTATION_VERSION='toono-ludii1314-17-exact-distance3-v1'
def move_name(source,target):
    if type(source)is not int or type(target)is not int or not 0<=source<N or not 0<=target<N or source==target:raise ValueError('Invalid Toono endpoints')
    return NAMES[source]+'-'+NAMES[target]
def endpoints(move):
    if not isinstance(move,str) or len(parts:=move.split('-'))!=2 or any(p not in INDEX for p in parts):raise ValueError('Invalid Toono endpoints')
    return INDEX[parts[0]],INDEX[parts[1]]
@dataclass(frozen=True)
class Outcome:
    winner:bool|None
    termination:str='capture_all'
    def result(self):return '1/2-1/2' if self.winner is None else '1-0' if self.winner else '0-1'
class Board:
    def __init__(self,points=None,turn=True,moves=()):
        points=INITIAL if points is None else tuple(points)
        if len(points)!=N or type(turn)is not bool or any(type(p)is not int or p not in (0,1,2) for p in points) or max(points.count(1),points.count(2))>6 or not any(points):raise ValueError('Invalid Toono position')
        self.points=tuple(points);self.turn=turn;self.moves=();self.root=dict(points=list(points),turn=turn)
        for move in moves:self.push(move)
    @property
    def player(self):return 1 if self.turn else 2
    @property
    def counts(self):return self.points.count(1),self.points.count(2)
    def outcome(self):
        if not self.counts[0]:return Outcome(False)
        if not self.counts[1]:return Outcome(True)
        return None
    @cached_property
    def legal_moves(self):
        if self.outcome():return ()
        return tuple(move_name(a,b) for a,p in enumerate(self.points) if p==self.player for b in JUMPS[a] if self.points[b]!=self.player)
    def resolve(self,move):
        if move not in self.legal_moves:raise ValueError('Illegal Toono move')
        a,b=endpoints(move);p=list(self.points);captured=(b,) if p[b] else ();p[b]=p[a];p[a]=0
        return tuple(p),captured
    def copy(self):
        b=object.__new__(Board);b.__dict__=dict(self.__dict__);return b
    def push(self,move):
        self.points,_=self.resolve(move);self.turn=not self.turn;self.moves=(*self.moves,move);self.__dict__.pop('legal_moves',None)
    def successor(self,move):
        b=self.copy();b.push(move);return b
    def position_key(self):return self.points,self.turn
    def snapshot(self):return dict(root=dict(self.root),moves=list(self.moves),representation=REPRESENTATION_VERSION)
def restore(obs):
    if obs.get('representation')!=REPRESENTATION_VERSION:raise ValueError('Incompatible Toono representation')
    return Board(**obs['root'],moves=obs['moves'])
