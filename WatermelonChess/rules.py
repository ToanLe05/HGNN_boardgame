"""Single-enemy surround capture, explicit victim choice; no invented draw.

No group capture, jumping, self-removal or automatic repetition/no-capture rule.
No-move loss is an explicit research convention. Root/history are preserved.
"""
from dataclasses import dataclass
from collections import Counter
from functools import cached_property
import re
from .topology import NEIGHBORS
REPRESENTATION_VERSION='watermelon-21-single-surround-choice-v1'
INITIAL=tuple(1 if i in (5,9,10,11,19,20) else 2 if i in (7,13,14,15,16,17) else 0 for i in range(21))

def owner(piece):return piece
def move_name(source,target,capture=-1):
    if any(type(n) is not int or not 0<=n<21 for n in (source,target)) or source==target or type(capture) is not int or not -1<=capture<21:
        raise ValueError('Invalid site/action')
    return f'{source}:{target}:{capture}'
def parse_move(move):
    if not isinstance(move,str) or not re.fullmatch(r'(?:0|[1-9][0-9]?):(?:0|[1-9][0-9]?):(?:-1|0|[1-9][0-9]?)',move):raise ValueError('Expected source:target:victim (-1 for none)')
    values=tuple(map(int,move.split(':')));move_name(*values);return values
def endpoints(move):return parse_move(move)[:2]

@dataclass(frozen=True)
class Outcome:
    winner:bool|None
    termination:str
    def result(self):return '1/2-1/2' if self.winner is None else '1-0' if self.winner else '0-1'

class Board:
    def __init__(self,points=INITIAL,turn=True,moves=()):
        points=tuple(points)
        if len(points)!=21 or any(type(p) is not int or p not in (0,1,2) for p in points) or type(turn) is not bool:raise ValueError('Need 21 piece IDs and bool turn')
        if any(points.count(p)>6 for p in (1,2)) or all(points.count(p)<=2 for p in (1,2)):raise ValueError('Invalid piece counts')
        self.points,self.turn=points,turn;self.root=dict(points=list(points),turn=turn)
        self.moves=();self.last_captures=();self.counts=Counter({self.position_key():1})
        for move in moves:self.push(move)
    @property
    def player(self):return 1 if self.turn else 2
    def position_key(self):return self.points,self.turn
    @cached_property
    def move_data(self):
        result={}
        for source,p in enumerate(self.points):
            if p!=self.player:continue
            for target in NEIGHBORS[source]:
                if self.points[target]:continue
                trial=list(self.points);trial[source]=0;trial[target]=p
                victims=[i for i,q in enumerate(trial) if q==3-p and all(trial[n]==p for n in NEIGHBORS[i])]
                for victim in victims or [-1]:result[move_name(source,target,victim)]=victim
        return result
    @cached_property
    def _outcome(self):
        for p in (1,2):
            if self.points.count(p)<=2:return Outcome(p==2,'opponent_reduced_to_two')
        if not self.move_data:return Outcome(not self.turn,'no_legal_moves_loss')
        return None
    def outcome(self):return self._outcome
    @property
    def legal_moves(self):return () if self.outcome() is not None else tuple(self.move_data)
    def copy(self):
        b=object.__new__(Board);b.__dict__=self.__dict__.copy();b.counts=self.counts.copy();return b
    def push(self,move):
        source,target,victim=parse_move(move)
        if move not in self.legal_moves:raise ValueError('Illegal Watermelon action')
        points=list(self.points);points[target]=points[source];points[source]=0
        if victim>=0:points[victim]=0
        self.points=tuple(points);self.turn=not self.turn;self.moves=(*self.moves,move)
        self.last_captures=() if victim<0 else (victim,);self.counts[self.position_key()]+=1
        for key in ('move_data','_outcome'):self.__dict__.pop(key,None)
    def successor(self,move):
        b=self.copy();b.push(move);return b
    def snapshot(self):return dict(root=dict(self.root),moves=list(self.moves),representation=REPRESENTATION_VERSION)

def restore(observation):
    if observation.get('representation')!=REPRESENTATION_VERSION:raise ValueError('Incompatible Watermelon rules')
    return Board(**observation['root'],moves=observation['moves'])
