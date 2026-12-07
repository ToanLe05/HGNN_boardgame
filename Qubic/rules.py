"""Free-placement 4x4x4 Qubic; standard76 and Ludii56 remain distinct."""
from dataclasses import dataclass
from functools import cached_property
import re
from .topology import winning_lines
REPRESENTATION_VERSION='qubic-4x4x4-standard76-ludii56-v1'
def move_site(move):
    if not isinstance(move,str) or not re.fullmatch(r'[a-d][1-4]@[1-4]',move):raise ValueError('Expected a1@1..d4@4')
    return (int(move[3])-1)*16+(int(move[1])-1)*4+ord(move[0])-97
def move_name(site):
    if type(site)is not int or not 0<=site<64:raise ValueError('Invalid Qubic site')
    return chr(97+site%4)+str(site//4%4+1)+'@'+str(site//16+1)
@dataclass(frozen=True)
class Outcome:
    winner:bool|None
    termination:str
    def result(self):return '1/2-1/2' if self.winner is None else '1-0' if self.winner else '0-1'
class Board:
    def __init__(self,points=None,turn=True,variant='standard76',moves=()):
        self.lines=winning_lines(variant);points=[0]*64 if points is None else list(points)
        if len(points)!=64 or any(type(p)is not int or p not in (0,1,2) for p in points) or type(turn)is not bool:raise ValueError('Invalid Qubic board')
        self.points=tuple(points);self.turn=turn;self.variant=variant;self.moves=();self.root=dict(points=points,turn=turn,variant=variant)
        for move in moves:self.push(move)
    @property
    def player(self):return 1 if self.turn else 2
    @cached_property
    def _outcome(self):
        winners={self.points[line[0]] for line in self.lines if self.points[line[0]] and len({self.points[i] for i in line})==1}
        if len(winners)>1:raise ValueError('Both sides cannot already have won')
        if winners:return Outcome(next(iter(winners))==1,'four_in_line')
        if all(self.points):return Outcome(None,'board_full')
        return None
    def outcome(self):return self._outcome
    @property
    def legal_moves(self):return () if self.outcome() else tuple(move_name(i) for i,p in enumerate(self.points) if not p)
    def copy(self):
        b=object.__new__(Board);b.__dict__=dict(self.__dict__);return b
    def push(self,move):
        i=move_site(move)
        if move not in self.legal_moves:raise ValueError('Illegal Qubic placement')
        p=list(self.points);p[i]=self.player;self.points=tuple(p);self.turn=not self.turn;self.moves=(*self.moves,move);self.__dict__.pop('_outcome',None)
    def successor(self,move):
        b=self.copy();b.push(move);return b
    def position_key(self):return self.variant,self.points,self.turn
    def snapshot(self):return dict(root=dict(self.root),moves=list(self.moves),representation=REPRESENTATION_VERSION)
def restore(obs):
    if obs.get('representation')!=REPRESENTATION_VERSION:raise ValueError('Incompatible Qubic representation')
    return Board(**obs['root'],moves=obs['moves'])
