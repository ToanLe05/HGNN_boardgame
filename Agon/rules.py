"""Agon fixed setup, captured flags, queen-first release and throne result."""
from collections import Counter
from dataclasses import dataclass
from functools import cached_property
import re
from .topology import NUM_NODES,RINGS,CENTER,INNER,OUTER,NEIGHBORS,opposite_pairs,sandwich_targets
REPRESENTATION_VERSION='agon-ludii-1.3.14-fixed-v1'
INITIAL=tuple(1 if i in (89,60,20,3,6,51) else 2 if i in (87,84,39,1,30,70) else 3 if i==85 else 4 if i==5 else 0 for i in range(91))
def owner(piece):return 0 if piece==0 else 1 if piece in (1,3) else 2
def endpoints(move):
    if not isinstance(move,str) or not re.fullmatch(r'(?:0|[1-9][0-9]*):(?:0|[1-9][0-9]*)',move):raise ValueError('Invalid Agon move')
    a,b=map(int,move.split(':'))
    if not 0<=a<91 or not 0<=b<91 or a==b:raise ValueError('Invalid Agon endpoints')
    return a,b
def move_name(a,b):
    move=f'{a}:{b}';endpoints(move);return move
@dataclass(frozen=True)
class Outcome:
    winner:bool|None
    termination:str
    def result(self):return '1/2-1/2' if self.winner is None else '1-0' if self.winner else '0-1'
class Board:
    def __init__(self,points=INITIAL,turn=True,captured=(),moves=()):
        points=tuple(points);captured=frozenset(captured)
        if len(points)!=91 or type(turn)is not bool or any(type(p)is not int or p not in range(5) for p in points) or any(not 0<=i<91 or not points[i] for i in captured):raise ValueError('Invalid Agon board/flags')
        self.points=points;self.turn=turn;self.captured=captured;self.moves=();self.root=dict(points=list(points),turn=turn,captured=sorted(captured));self.counts=Counter([self.position_key()])
        for move in moves:self.push(move)
    @property
    def player(self):return 1 if self.turn else 2
    def position_key(self):return self.points,self.turn,tuple(sorted(self.captured))
    @cached_property
    def release_sources(self):
        sources=tuple(i for i in sorted(self.captured) if owner(self.points[i])==self.player)
        queens=tuple(i for i in sources if self.points[i]>=3)
        return queens or sources
    @cached_property
    def move_data(self):
        result={}
        for a,p in enumerate(self.points):
            if owner(p)!=self.player or self.release_sources and a not in self.release_sources:continue
            release=bool(self.release_sources)
            targets=range(91) if release and p>=3 else OUTER if release else NEIGHBORS[a]
            for b in targets:
                if self.points[b] or (not release and (RINGS[b]>RINGS[a] or p<3 and b==CENTER)):continue
                trial=list(self.points);trial[b],trial[a]=p,0
                if not release and any(owner(trial[x])==owner(trial[y])==3-self.player for x,y in opposite_pairs(b)):continue
                flags=(self.captured-{a}) if release else self.captured
                if not release:flags=flags|{victim for victim,support in sandwich_targets(b) if owner(trial[victim])==3-self.player and owner(trial[support])==self.player}
                result[move_name(a,b)]=(tuple(trial),frozenset(flags))
        return result
    @cached_property
    def _outcome(self):
        for player in (1,2):
            if all(self.points[i]==player for i in INNER):return Outcome((player==1) if self.points[CENTER]==player+2 else (player!=1),'throne_surround')
        if not self.move_data:return Outcome(None,'no_moves_research_convention')
        return None
    def outcome(self):return self._outcome
    @property
    def legal_moves(self):return () if self.outcome() else tuple(self.move_data)
    def copy(self):
        b=object.__new__(Board);b.__dict__=dict(self.__dict__);b.counts=self.counts.copy();return b
    def push(self,move):
        if move not in self.legal_moves:raise ValueError('Illegal Agon move')
        self.points,self.captured=self.move_data[move];self.turn=not self.turn;self.moves=(*self.moves,move);self.counts[self.position_key()]+=1
        for key in ('release_sources','move_data','_outcome'):self.__dict__.pop(key,None)
    def successor(self,move):
        b=self.copy();b.push(move);return b
    def snapshot(self):return dict(root=dict(self.root),moves=list(self.moves),representation=REPRESENTATION_VERSION)
def restore(obs):
    if obs.get('representation')!=REPRESENTATION_VERSION:raise ValueError('Incompatible Agon representation')
    return Board(**obs['root'],moves=obs['moves'])
