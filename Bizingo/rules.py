"""Bizingo, matching the official Ludii 1.3.14 movement/capture rules.

Pieces 1/2 are soldiers, 3/4 captains. Player 1 stays on phase 1, player 2
on phase 0. Capture effects are simultaneous; suicide applies only if no enemy
was captured. Reducing either army to <=2 wins. No invented repetition draw.
"""
from dataclasses import dataclass
from functools import cached_property
from .topology import N, NAMES, INDEX, PHASE, ORTHOGONAL, MOVEMENT, OUTER, INITIAL
REPRESENTATION_VERSION = 'bizingo-ludii1314-157-custodial-v1'

def owner(piece):return 0 if piece == 0 else 1 if piece in (1,3) else 2

def move_name(source,target):return NAMES[source]+'-'+NAMES[target]

def endpoints(move):
    if not isinstance(move,str) or len(parts:=move.split('-'))!=2 or any(s not in INDEX for s in parts):
        raise ValueError('Expected source-target using Ludii cell labels')
    return INDEX[parts[0]],INDEX[parts[1]]

@dataclass(frozen=True)
class Outcome:
    winner:bool|None
    termination:str
    def result(self):return '1/2-1/2' if self.winner is None else '1-0' if self.winner else '0-1'

class Board:
    def __init__(self,points=None,turn=True,moves=()):
        points=INITIAL if points is None else tuple(points)
        if len(points)!=N or type(turn) is not bool or any(type(p) is not int or not 0<=p<=4 for p in points):
            raise ValueError('Need 157 cells, pieces 0..4 and boolean turn')
        if any(p and PHASE[i] != 2-owner(p) for i,p in enumerate(points)):
            raise ValueError('Army on the wrong triangle phase')
        counts=[sum(owner(p)==s for p in points) for s in (1,2)]
        if (any(c>18 for c in counts) or points.count(1)>16 or points.count(2)>16
                or points.count(3)>2 or points.count(4)>2):
            raise ValueError('Too many soldiers/captains')
        if all(c<=2 for c in counts):raise ValueError('Both armies cannot already have lost')
        self.points,self.turn=points,turn
        self.moves=()
        self.root=dict(points=list(points),turn=turn)
        for move in moves:self.push(move)
    @property
    def player(self):return 1 if self.turn else 2
    @cached_property
    def counts(self):return tuple(sum(owner(p)==s for p in self.points) for s in (1,2))
    @cached_property
    def result(self):
        for p,c in enumerate(self.counts,1):
            if c<=2:return Outcome(p!=1,'opponent_reduced_to_two')
        return None
    def outcome(self):return self.result
    @cached_property
    def legal_moves(self):
        if self.outcome() is not None:return ()
        return tuple(move_name(i,j) for i,p in enumerate(self.points) if owner(p)==self.player
                     for j in MOVEMENT[i] if self.points[j]==0)
    def resolve(self,move):
        """Return post-move pieces, enemy captures, suicide; leave Board untouched."""
        if move not in self.legal_moves:raise ValueError('Illegal Bizingo move')
        a,b=endpoints(move);pieces=list(self.points);pieces[b]=pieces[a];pieces[a]=0
        captured=[]
        for victim in ORTHOGONAL[b]:
            if owner(pieces[victim]) != 3-self.player:continue
            around=ORTHOGONAL[victim]
            if not all(owner(pieces[j])==self.player for j in around):continue
            needs_captain=pieces[victim]>=3 or (victim in OUTER and PHASE[victim]==0)
            if needs_captain and not any(pieces[j]==self.player+2 for j in around):continue
            captured.append(victim)
        suicide=not captured and len(ORTHOGONAL[b])==3 and all(owner(pieces[j])==3-self.player for j in ORTHOGONAL[b])
        for i in captured:pieces[i]=0
        if suicide:pieces[b]=0
        return tuple(pieces),tuple(captured),suicide
    def copy(self):
        b=object.__new__(Board);b.__dict__=self.__dict__.copy();return b
    def push(self,move):
        self.points,_,_=self.resolve(move);self.turn=not self.turn;self.moves=(*self.moves,move)
        for key in ('counts','result','legal_moves'):self.__dict__.pop(key,None)
    def successor(self,move):
        b=self.copy();b.push(move);return b
    def position_key(self):return self.points,self.turn
    def snapshot(self):return dict(root=dict(self.root,points=list(self.root['points'])),moves=list(self.moves),representation=REPRESENTATION_VERSION)

def restore(observation):
    if observation.get('representation')!=REPRESENTATION_VERSION:raise ValueError('Incompatible Bizingo representation')
    return Board(**observation['root'],moves=observation['moves'])
